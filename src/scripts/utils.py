import pandas as pd
import numpy as np
import torch
import random
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import pytorch_lightning as pl


from config import PreprocessConfig

def preprocess(df, config):
    # Extracting data in json dictionaries
    df['_id'] = df['_id'].apply(lambda x: x['$oid'])
    df['date'] = df['date'].apply(lambda x: x['$date'])

    # Converting date to datetime format
    df['date'] = pd.to_datetime(df['date'])

    # Filter course/module if specified
    if config.module_filter:
        df = df[df['module'].isin(config.module_filter)].copy()

    # Dropping rows with negative points
    df.drop(df[df['points'] < 0].index, inplace=True)

    # Creating the new submission correctness feature
    df['correctness'] = (df['points'] == 100).astype(int)

    # Dropping points column as we have created the correctness feature
    df.drop(columns=['points'], inplace=True)

    # Excluding students with less than 20 submissions
    student_count = df['user'].value_counts()
    students_to_exclude = student_count[student_count < config.min_student_subs].index
    df = df[~df['user'].isin(students_to_exclude)]

    return df

def setup_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pl.seed_everything(seed)
    

def create_splits(df, test_size, val_size, n_folds):
    """Student-level stratified splits on correctness ratio."""
    # Compute per-student correctness rate
    student_stats = (
        df.groupby("user")["correctness"]
        .mean()
        .reset_index()
        .rename(columns={"correctness": "correct_rate"})
    )

    # Bin correctness into strata
    bins = [0.0, 0.3, 0.7, 1.0]
    labels = [0, 1, 2]
    student_stats["stratum"] = pd.cut(
        student_stats["correct_rate"], bins=bins, labels=labels, include_lowest=True
    )

    students = student_stats["user"].to_numpy()
    strata = student_stats["stratum"].to_numpy()

    # Train+val vs test, stratified by correctness stratum
    train_val, test, strat_train_val, strat_test = train_test_split(
        students, strata, test_size=test_size, random_state=0, stratify=strata
    )

    folds = {}
    for fold in range(n_folds):
        train, val, strat_train, strat_val = train_test_split(
            train_val, strat_train_val, test_size=val_size, random_state=fold, stratify=strat_train_val
        )

        folds[f"train_fold_{fold}"] = train.tolist()
        folds[f"val_fold_{fold}"] = val.tolist()

    splits = {
        "train": train_val.tolist(),
        "test": test.tolist(),
    }
    splits.update(folds)
    return splits

def write_file(file, seqs, students):
    for s in students:
        file.write(str(s))
        file.write(',\n')

        file.write(str(seqs[s]['length']))
        file.write(',\n')

        file.write(','.join(seqs[s]['id']))
        file.write(',\n')

        file.write(','.join(seqs[s]['problems']))
        file.write(',\n')

        file.write(','.join(seqs[s]['correctness']))
        file.write(',\n')


def performance_granular(batch, pred, ground_truth, prediction, epoch, config):
    preds = {k: [] for k in range(config.n_ques)}
    gts = {k: [] for k in range(config.n_ques)}
    first_preds = {k: [] for k in range(config.n_ques)}
    first_gts = {k: [] for k in range(config.n_ques)}
    scores = {}
    first_scores = {}

    for s in range(pred.shape[0]):
        delta = (batch[s][1:, 0:config.n_ques] + batch[s][1:, config.n_ques:config.n_ques * 2])
        temp = pred[s][:config.max_seq_len - 1].mm(delta.T)
        index = torch.tensor([[i for i in range(config.max_seq_len - 1)]],
                             dtype=torch.long)
        p = temp.gather(0, index)[0].detach().cpu().numpy()
        a = (((batch[s][:, 0:config.n_ques] - batch[s][:, config.n_ques:config.n_ques * 2]).sum(1) + 1) // 2)[
            1:].detach().cpu().numpy()

        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                delta = delta.detach().cpu().numpy()[i:]
                break

        for i in range(len(p)):
            for j in range(config.n_ques):
                if delta[i, j] == 1:
                    preds[j].append(p[i])
                    gts[j].append(a[i])
                    if i == 0 or delta[i - 1, j] != 1:
                        first_preds[j].append(p[i])
                        first_gts[j].append(a[i])

    first_total_gts = []
    first_total_preds = []
    for j in range(config.n_ques):
        f1 = metrics.f1_score(gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        recall = metrics.recall_score(gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        precision = metrics.precision_score(gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        acc = metrics.accuracy_score(gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0))
        try:
            auc = metrics.roc_auc_score(gts[j], preds[j])
        except ValueError:
            auc = 0.5
        scores[j] = [auc, f1, recall, precision, acc]


        first_f1 = metrics.f1_score(first_gts[j], np.where(np.array(first_preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        first_recall = metrics.recall_score(first_gts[j], np.where(np.array(first_preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        first_precision = metrics.precision_score(first_gts[j], np.where(np.array(first_preds[j]) > 0.5, 1, 0), pos_label=0, zero_division=0)
        first_acc = metrics.accuracy_score(first_gts[j], np.where(np.array(first_preds[j]) > 0.5, 1, 0))
        try:
            first_auc = metrics.roc_auc_score(first_gts[j], first_preds[j])
        except ValueError:
            first_auc = 0.5

        first_total_gts.extend(first_gts[j])
        first_total_preds.extend(first_preds[j])

        first_scores[j] = [first_auc, first_f1, first_recall, first_precision, first_acc]


    f1 = metrics.f1_score(ground_truth.detach().numpy(),
                          torch.where(prediction > 0.5, torch.tensor(1), torch.tensor(0)).detach().numpy(), pos_label=0,
                          zero_division=0)
    recall = metrics.recall_score(ground_truth.detach().numpy(),
                                  torch.where(prediction > 0.5, torch.tensor(1), torch.tensor(0)).detach().numpy(),
                                  pos_label=0, zero_division=0)
    precision = metrics.precision_score(
        ground_truth.detach().numpy(),
        torch.where(prediction > 0.5, torch.tensor(1), torch.tensor(0)).detach().numpy(), pos_label=0, zero_division=0)
    acc = metrics.accuracy_score(
        ground_truth.detach().numpy(),
        torch.where(prediction > 0.5, torch.tensor(1), torch.tensor(0)).detach().numpy())
    auc = metrics.roc_auc_score(
        ground_truth.detach().numpy(),
        prediction.detach().numpy())

    cm = metrics.confusion_matrix(ground_truth.detach().numpy(), torch.where(prediction > 0.5, torch.tensor(1), torch.tensor(0)).detach().numpy(), labels=[0, 1])
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])


    first_total_f1 = metrics.f1_score(first_total_gts, np.where(np.array(first_total_preds) > 0.5, 1, 0), pos_label=0, zero_division=0)
    first_total_recall = metrics.recall_score(first_total_gts, np.where(np.array(first_total_preds) > 0.5, 1, 0), pos_label=0, zero_division=0)
    first_total_precision = metrics.precision_score(first_total_gts, np.where(np.array(first_total_preds) > 0.5, 1, 0), pos_label=0, zero_division=0)
    first_total_acc = metrics.accuracy_score(first_total_gts, np.where(np.array(first_total_preds) > 0.5, 1, 0))
    try:
        first_total_auc = metrics.roc_auc_score(first_total_gts, first_total_preds)
    except ValueError:
        first_total_auc = 0.5

    first_total_scores = [first_total_auc, first_total_f1, first_total_recall, first_total_precision, first_total_acc]

    #print(f"[DEBUG] Per-question AUCs: {[s[0] for s in scores[:3]]}")  # First 3 questions
    #print(f"[DEBUG] Overall AUC/F1: {auc:.3f}/{f1:.3f}")

    return first_total_scores, first_scores, scores, [auc, f1, recall, precision, acc, tp, tn, fp, fn]
