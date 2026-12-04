import torch
import torch.nn as nn
import pytorch_lightning as pl
import pandas as pd
import numpy as np
import os

from utils import performance_granular


# Defining the dkt lightening class
class DKTLightningModel(pl.LightningModule):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, lr, config, class_weights=None):
        super(DKTLightningModel, self).__init__()

        # Basic configurations
        self.save_hyperparameters(ignore=['config'])
        self.config = config
        self.num_of_questions = config.n_ques
        self.max_step = config.max_seq_len

        # Basic model architecture
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.output_dim = output_dim

        # LSTM architecture
        self.rnn = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True)
        self.fc = nn.Linear(self.hidden_dim, self.output_dim)
        self.sig = nn.Sigmoid()

        # Class Weights Setup
        # Using register_buffer ensures the tensors automatically move to the correct GPU/device
        if class_weights is not None:
            self.register_buffer('weight_0', torch.tensor(class_weights[0], dtype=torch.float32))
            self.register_buffer('weight_1', torch.tensor(class_weights[1], dtype=torch.float32))
        else:
            # Default weights to 1.0 if none are provided
            self.register_buffer('weight_0', torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer('weight_1', torch.tensor(1.0, dtype=torch.float32))

        # Defining loss function and learning rate
        self.crossEntropy = nn.BCELoss(reduction='none')
        self.lr = lr

        # List to store evaluation outputs
        self.test_step_outputs = []

        self.predict_outputs = []

    def forward(self, x):
        out, hn = self.rnn(x)
        res = self.sig(self.fc(out))
        return res

    def compute_loss(self, pred, batch):
        loss = 0
        p_list = []
        a_list = []

        for student in range(pred.shape[0]):
            delta = batch[student][:, 0:self.num_of_questions] + batch[student][:, self.num_of_questions:self.num_of_questions * 2]

            temp = pred[student][:self.max_step - 1].mm(delta[1:].t())
            index = torch.tensor([[i for i in range(self.max_step - 1)]],
                                 dtype=torch.long, device=self.device)
            p = temp.gather(0, index)[0]

            a = (((batch[student][:, 0:self.num_of_questions] - batch[student][:, self.num_of_questions:self.num_of_questions * 2]).sum(1) + 1) // 2)[1:]

            for i in range(len(p)):
                if p[i] > 0:
                    p = p[i:]
                    a = a[i:]
                    break

            # --- APPLIED CLASS WEIGHTS LOGIC ---
            # Get the raw loss without averaging
            unreduced_loss = self.crossEntropy(p, a)

            # Map ground truth (a) to the corresponding weights.
            # (using >= 0.5 to safely handle float tensors representing 1.0)
            step_weights = torch.where(a >= 0.5, self.weight_1, self.weight_0)

            # Multiply raw loss by weights, then calculate the mean
            weighted_loss = (unreduced_loss * step_weights).mean()
            loss += weighted_loss

            p_list.append(p)
            a_list.append(a)

        prediction = torch.cat(p_list) if p_list else torch.tensor([], device=self.device)
        ground_truth = torch.cat(a_list) if a_list else torch.tensor([], device=self.device)

        return loss, prediction, ground_truth

    def training_step(self, batch, batch_idx):
        """Replaces train_epoch"""
        batch_new = batch[:, :-1, :]
        pred = self(batch_new)

        loss, _, _ = self.compute_loss(pred, batch[:, :, :self.config.n_ques * 2])

        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss


    def validation_step(self, batch, batch_idx):
        """Identical to test_step, but runs during training to track progress."""
        batch_new = batch[:, :-1, :]
        pred = self(batch_new)
        loss, p, a = self.compute_loss(pred, batch)

        self.log('val_loss', loss, prog_bar=True, sync_dist=True)

        # Store outputs just like in test_step
        if not hasattr(self, 'val_step_outputs'):
            self.val_step_outputs = []

        self.val_step_outputs.append({
            'batch': batch.cpu(),
            'pred': pred.cpu(),
            'p': p.cpu(),
            'a': a.cpu()
        })
        return loss

    def on_validation_epoch_end(self):
        """Calculates your granular metrics at the end of the validation epoch."""
        if not hasattr(self, 'val_step_outputs') or len(self.val_step_outputs) == 0:
            return

        full_data = torch.cat([x['batch'] for x in self.val_step_outputs])
        preds = torch.cat([x['pred'] for x in self.val_step_outputs])
        prediction = torch.cat([x['p'] for x in self.val_step_outputs])
        ground_truth = torch.cat([x['a'] for x in self.val_step_outputs])

        # Call your granular performance tracker
        _, _, _, general_scores = performance_granular(
            full_data, preds, ground_truth, prediction, self.current_epoch, self.config
        )

        auc, f1, recall, precision, acc = general_scores

        # Log validation metrics! These will show up in Tensorboard as learning curves.
        self.log('val_auc', auc, prog_bar=True, sync_dist=True)
        self.log('val_f1', f1, sync_dist=True)
        self.log('val_recall', recall, sync_dist=True)
        self.log('val_precision', precision, sync_dist=True)
        self.log('val_acc', acc, sync_dist=True)

        self.val_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        """Replaces the batch loop inside test_epoch"""
        batch_new = batch[:, :-1, :]
        pred = self(batch_new)
        loss, p, a = self.compute_loss(pred, batch)

        self.log('test_loss', loss, prog_bar=True, sync_dist=True)

        # Store outputs for the epoch-end calculation
        # Move to CPU here to prevent GPU memory buildup over the epoch
        self.test_step_outputs.append({
            'batch': batch.cpu(),
            'pred': pred.cpu(),
            'p': p.cpu(),
            'a': a.cpu()
        })

        return loss

    def on_test_epoch_end(self):
        """Replaces the aggregation and evaluation part of test_epoch"""
        # Concatenate all batches accumulated over the test epoch
        full_data = torch.cat([x['batch'] for x in self.test_step_outputs])
        preds = torch.cat([x['pred'] for x in self.test_step_outputs])
        prediction = torch.cat([x['p'] for x in self.test_step_outputs])
        ground_truth = torch.cat([x['a'] for x in self.test_step_outputs])

        # Call your custom granular performance tracker
        first_total_scores, first_scores, scores, general_scores = performance_granular(
            full_data, preds, ground_truth, prediction, self.current_epoch, self.config
        )

        # Log any high-level metrics you want tracked in TensorBoard/WandB
        auc, f1, recall, precision, acc, tp, tn, fp, fn = general_scores
        first_auc, first_f1, first_recall, first_precision, first_acc = first_total_scores

        self.log('test_auc', auc, sync_dist=True)
        self.log('test_f1', f1, sync_dist=True)
        self.log('test_recall', recall, sync_dist=True)
        self.log('test_precision', precision, sync_dist=True)
        self.log('test_acc', acc, sync_dist=True)

        self.log('test_tp', tp)
        self.log('test_tn', tn)
        self.log('test_fp', fp)
        self.log('test_fn', fn)

        self.log('test_first_auc', first_auc, sync_dist=True)
        self.log('test_first_f1', first_f1, sync_dist=True)
        self.log('test_first_recall', first_recall, sync_dist=True)
        self.log('test_first_precision', first_precision, sync_dist=True)
        self.log('test_first_acc', first_acc, sync_dist=True)

        # Overall exercise metrics (exercise_id 0 to n_ques-1)
        exercise_df = pd.DataFrame(scores).T
        exercise_df.index.name = 'exercise_id'
        exercise_df.columns = ['auc', 'f1', 'recall', 'precision', 'acc']

        # First-attempt exercise metrics
        first_exercise_df = pd.DataFrame(first_scores).T
        first_exercise_df.index.name = 'exercise_id'
        first_exercise_df.columns = ['first_auc', 'first_f1', 'first_recall', 'first_precision', 'first_acc']

        # Combine
        exercise_metrics = pd.concat([exercise_df, first_exercise_df], axis=1)

        model_name = getattr(self.hparams, 'model_name')
        data_split = getattr(self.hparams, 'data_split')
        fold = getattr(self.hparams, 'fold')

        # Save metrics next to checkpoints
        results_dir = f"checkpoints/{model_name}/{data_split}"
        os.makedirs(results_dir, exist_ok=True)

        exercise_metrics = exercise_metrics.reset_index()
        exercise_metrics['fold'] = fold

        exercise_metrics.to_csv(
            os.path.join(results_dir, f"exercise_metrics_fold_{fold}.csv"),
            index=False
        )

        # Clear memory for the next run
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        """Configure your optimizer here."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def predict_step(self, batch, batch_idx):
        """
        Runs a forward pass without loss computation and accumulates
        the raw batch tensor + full knowledge-state predictions for
        every student in the batch.
        """
        # Feed all timesteps except the last (same convention as test_step)
        batch_new = batch[:, :-1, :]
        pred = self(batch_new)   # (B, T-1, n_ques)

        self.predict_outputs.append({
            'batch': batch.cpu(),   # full batch — needed to recover delta / actuals
            'pred': pred.cpu(),     # full knowledge-state matrix
        })

        return pred

    def on_predict_epoch_end(self):
        """Calls save_predictions once all batches have been processed."""
        full_data = torch.cat([x['batch'] for x in self.predict_outputs])
        preds     = torch.cat([x['pred']  for x in self.predict_outputs])

        n_ques = self.num_of_questions
        rows = []

        for s in range(preds.shape[0]):
            # --- THE FIX: Look at the CURRENT interaction to find padding ---
            # curr_interactions[t] = one-hot of the problem attempted at step t
            curr_interactions = (
                full_data[s][:-1, 0:n_ques]
                + full_data[s][:-1, n_ques:n_ques * 2]
            ).detach().cpu().numpy()   # shape: (T-1, n_ques)

            # next_interactions[t] = one-hot of the problem attempted at step t+1 (the target)
            next_interactions = (
                full_data[s][1:, 0:n_ques]
                + full_data[s][1:, n_ques:n_ques * 2]
            ).detach().cpu().numpy()   # shape: (T-1, n_ques)

            # actual outcome for step t+1 (derived from correct/incorrect one-hots)
            a = (
                ((full_data[s][:, 0:n_ques] - full_data[s][:, n_ques:n_ques * 2]).sum(1) + 1) // 2
            )[1:].detach().cpu().numpy()   # shape: (T-1,)

            # full knowledge-state matrix from the model
            p = preds[s].detach().cpu().numpy()   # shape: (T-1, n_ques)

            # --- find the first valid current interaction (sum > 0) ---
            start = None
            for i in range(len(curr_interactions)):
                if np.sum(curr_interactions[i]) > 0:
                    start = i
                    break

            if start is None:
                # Entire sequence is padding or only has 1 interaction — skip this student
                continue

            # Trim to the valid (predictable) portion
            next_interactions = next_interactions[start:]   # (valid_T, n_ques)
            a                 = a[start:]                   # (valid_T,)
            p                 = p[start:]                   # (valid_T, n_ques)

            # Derive the integer index of the next problem
            next_problems = np.argmax(next_interactions, axis=1)   # (valid_T,)

            # Predicted probability specifically for the next problem attempted
            predicted_prob = p[np.arange(len(p)), next_problems]

            for t in range(len(p)):
                row = {
                    'student_idx':    s,
                    'timestep':       t,
                    'next_problem':   int(next_problems[t]),
                    'actual':         int(a[t]),
                    'predicted_prob': float(predicted_prob[t]),
                    'knowledge_state': p[t].tolist()
                }

                rows.append(row)

        df = pd.DataFrame(rows)

        # You can customize this filename for code-dkt and qlc-dkt
        df.to_csv('predictions_dkt.csv', index=False)
        print(f"[predict] Saved {len(df)} predictions")

        self.predict_outputs.clear()
