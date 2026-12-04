import torch
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import pandas as pd

import os

from utils import performance_granular
from config import *

qlc_cfg = Qlc_Dkt_Config()


class AttentionPooler(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # A small neural network to score the importance of each item in the sequence
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x, mask=None):
        # x shape: [Batch, Sequence, Dim]
        scores = self.scorer(x)  # [Batch, Sequence, 1]

        if mask is not None:
            # Mask out padded items by setting their score to negative infinity
            scores = scores.masked_fill(mask.unsqueeze(-1), -1e9)

        weights = torch.softmax(scores, dim=1)  # [Batch, Sequence, 1]

        # Multiply weights by the original vectors and sum to get the pooled summary
        pooled_summary = torch.sum(weights * x, dim=1)  # [Batch, Dim]
        return pooled_summary, weights

# Defining the dkt lightening class
class QlcDKTLightningModel(pl.LightningModule):
    def __init__(self, input_dim, hidden_dim, layer_dim, transform_dim, output_dim, lr, qlc_layers, qlc_dropout, config, class_weights=None):
        super(QlcDKTLightningModel, self).__init__()

        # General configurations
        self.save_hyperparameters(ignore=['config'])
        self.lr = lr
        self.config = config
        self.num_of_questions = config.n_ques
        self.max_step = config.max_seq_len
        

        # Model architecture
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.output_dim = output_dim

        self.transform_dim = transform_dim

        self.qlc_layers = qlc_layers
        self.qlc_dropout = qlc_dropout

        self.qlc_embed_dim = 32 # The dimension we project each 6-dim attempt into



        # Code-DKT Specifics
        self.max_paths = 100
        self.path_dim = 384
        self.attention_input_size = self.path_dim + self.input_dim

        self.transform = nn.Linear(self.attention_input_size, self.transform_dim)
        self.embed_dropout = nn.Dropout(0.2)
        self.path_transformation_layer = nn.Linear(self.attention_input_size, self.attention_input_size)
        self.attention_layer = nn.Linear(self.attention_input_size, 1)
        self.attention_softmax = nn.Softmax(dim=2) # changed from 1


        # QLC-DKT Specifics
        self.max_num_qlc = 4
        self.max_num_attempts = 4
        self.attempt_dim = 7
        self.qlc_raw_dim = self.max_num_qlc * self.max_num_attempts * self.attempt_dim # 96

        # Rich QLC embeddings
        # Max attempt is 4, plus 0 for padding = vocab size 5
        self.emb_attempt = nn.Embedding(5, self.qlc_embed_dim, padding_idx=0)
        self.emb_type = nn.Embedding(23, self.qlc_embed_dim, padding_idx=0)
        self.emb_correct = nn.Embedding(3, self.qlc_embed_dim, padding_idx=0)
        self.emb_skip = nn.Embedding(3, self.qlc_embed_dim, padding_idx=0)
        self.emb_hint = nn.Embedding(6, self.qlc_embed_dim, padding_idx=0)


        # Continuous features (hints, difficulty)
        self.proj_diff = nn.Sequential(
            nn.Linear(1, self.qlc_embed_dim),
            nn.ReLU()
        )

        # NEW: Duration projection
        self.proj_duration = nn.Sequential(
            nn.Linear(1, self.qlc_embed_dim),
            nn.ReLU()
        )

        # Advanced Transformer and Pooling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.qlc_embed_dim,
            nhead=4,
            dim_feedforward=128,
            dropout=self.qlc_dropout,
            batch_first=True
        )

        # We process the sequence of attempts here
        self.qlc_transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.qlc_layers)

        # Attention pooler to summarize the attempts
        self.attempt_pooler = AttentionPooler(self.qlc_embed_dim)

        # Attention pooler to summarize the 4 QLCs
        self.qlc_pooler = AttentionPooler(self.qlc_embed_dim)

        self.qlc_final_compress = nn.Sequential(
            nn.Linear(self.qlc_embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(self.qlc_dropout)
        )


        # LSTM architecture
        self.rnn_input_dim = self.input_dim + self.transform_dim + 64

        self.rnn = nn.LSTM(self.rnn_input_dim, hidden_dim, layer_dim, batch_first=True)
        self.fc = nn.Linear(self.hidden_dim, self.output_dim)
        self.sig = nn.Sigmoid()


        # Class Weights Setup
        # Defining loss function and learning rate
        self.crossEntropy = nn.BCELoss(reduction='none')

        # Using register_buffer ensures the tensors automatically move to the correct GPU/device
        if class_weights is not None:
            self.register_buffer('weight_0', torch.tensor(class_weights[0], dtype=torch.float32))
            self.register_buffer('weight_1', torch.tensor(class_weights[1], dtype=torch.float32))
        else:
            # Default weights to 1.0 if none are provided
            self.register_buffer('weight_0', torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer('weight_1', torch.tensor(1.0, dtype=torch.float32))


        # List to store evaluation outputs and a list to store predictions for the predict_step
        self.test_step_outputs = []
        self.predict_outputs = []


    def forward(self, x):
        # Extract the three distinct parts of the input vector

        # DKT Correctness Vector [B, L, 224]
        rnn_first_part = x[:, :, :self.input_dim]  # (b,l,2q)

        # Code-DKT AST Vector [B, L, 38400]
        c2v_input = x[:, :, self.input_dim:self.input_dim + (self.max_paths * self.path_dim)]
        #print(f"[DEBUG] c2vinput shape: {c2v_input.shape}, expected [B,L,{self.max_paths},{self.path_dim}]")

        # QLC Raw Vector [B, L, 96]
        qlc_input = x[:, :, self.input_dim + (self.max_paths * self.path_dim):]


        # Process Code-DKT Features
        rnn_attention_part = torch.stack([rnn_first_part] * self.max_paths, dim=-2)
        c2v_reshaped = c2v_input.reshape(x.size(0), x.size(1), self.max_paths, self.path_dim).float()

        full_embed = torch.cat((c2v_reshaped, rnn_attention_part), dim=3)
        if self.training:
            full_embed = self.embed_dropout(full_embed)

        full_embed_transformed = torch.tanh(self.path_transformation_layer(full_embed))
        context_weights = self.attention_layer(full_embed_transformed)
        attention_weights = self.attention_softmax(context_weights)
        code_vectors = torch.sum(torch.mul(full_embed, attention_weights), dim=2)
        code_vectors = torch.tanh(self.transform(code_vectors)) # Output: [B, L, 600]


        # Process QLC Features with Masked Transformer
        B, L, _ = qlc_input.shape

        # Reshape to isolate each individual attempt for the transformer
        qlc_reshaped = qlc_input.reshape(B * L * self.max_num_qlc, self.max_num_attempts, self.attempt_dim)

        # Create the padding mask.
        padding_mask = (qlc_reshaped[:, :, 0] == 0) # Shape: [B*L*4, 4]
        all_padded_rows = padding_mask.all(dim=1)
        padding_mask[all_padded_rows, 0] = False

        # Discretize and Embed ---
        # We must cast the categorical columns to integers
        att_nums = qlc_reshaped[:, :, 0].long()
        type_ids = qlc_reshaped[:, :, 1].long()
        is_corrs = qlc_reshaped[:, :, 2].long()
        hints    = qlc_reshaped[:, :, 3].long()
        diffs    = qlc_reshaped[:, :, 4].unsqueeze(-1) # keep continuous
        durations = qlc_reshaped[:, :, 5].unsqueeze(-1) # keep continuous
        skips    = qlc_reshaped[:, :, 6].long()

        # Shift real values by +1 so that 0 is strictly reserved for padding.
        # (~padding_mask) returns True for real attempts and False for padding.
        real_mask = (~padding_mask).long()

        type_ids = type_ids + real_mask
        is_corrs = is_corrs + real_mask
        skips = skips + real_mask
        hints = hints + real_mask

        # Sum the embeddings (The attempt embedding inherently provides Positional Encoding!)
        qlc_embedded = (
            self.emb_attempt(att_nums) +
            self.emb_type(type_ids) +
            self.emb_correct(is_corrs) +
            self.emb_skip(skips) +
            self.emb_hint(hints) +
            self.proj_diff(diffs) +
            self.proj_duration(durations)
        ) # [B*L*4, 4, 32]

        # Zero-out the padded positions to prevent bias leakage
        qlc_embedded = qlc_embedded.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        #assert not torch.isnan(qlc_embedded).any(), "NaN found in QLC features"
        
        # Transformer Pass
        qlc_transformer_out = self.qlc_transformer(qlc_embedded, src_key_padding_mask=padding_mask)

        # Attention Pooling over Attempts ---
        # Replaces .mean(dim=1)
        qlc_summary_per_q, _ = self.attempt_pooler(qlc_transformer_out, mask=padding_mask) # [B*L*4, 32]

        # Attention Pooling over QLCs ---
        qlc_summary_seq = qlc_summary_per_q.reshape(B * L, self.max_num_qlc, self.qlc_embed_dim)

        # We check if the FIRST attempt of a QLC was a pad (0). If so, the whole QLC is a pad.
        qlc_pad_mask = (qlc_input.reshape(B * L, self.max_num_qlc, self.max_num_attempts, self.attempt_dim)[:, :, 0, 0] == 0)

        # Fix fully padded rows so attention doesn't return NaN
        all_qlcs_padded = qlc_pad_mask.all(dim=1)
        qlc_pad_mask[all_qlcs_padded, 0] = False

        # Collapse the 4 QLCs into a single 32-dim state vector!
        final_qlc_state, _ = self.qlc_pooler(qlc_summary_seq, mask=qlc_pad_mask) # [B*L, 32]

        # Reshape back to timesteps
        final_qlc_state = final_qlc_state.reshape(B, L, self.qlc_embed_dim)

        # Compression and Fusion ---
        qlc_final_vector = self.qlc_final_compress(final_qlc_state)  # [B, L, 64]
        rnn_input = torch.cat((rnn_first_part, code_vectors, qlc_final_vector), dim=2)


        out, hn = self.rnn(rnn_input)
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

            #print(f"[DEBUG student {student}] delta shape: {delta.shape}, p[:3]: {p[:3]}, a[:3]: {a[:3]}")

            for i in range(len(p)):
                if p[i] > 0:
                    #print(f"[DEBUG] Found first p>0 at i={i if 'i' in locals() else 'none'}, pi={p[i]:.3f}, ai={a[i]}")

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

        self.log('test_loss', loss, prog_bar=True)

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

        self.log('test_auc', auc)
        self.log('test_f1', f1)
        self.log('test_recall', recall)
        self.log('test_precision', precision)
        self.log('test_acc', acc)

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
        df.to_csv('predictions_qlc-dkt.csv', index=False)
        print(f"[predict] Saved {len(df)} predictions")

        self.predict_outputs.clear()