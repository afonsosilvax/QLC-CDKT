import numpy as np
import itertools
import pandas as pd
import os
import torch
import ast

from config import *

# Loading model configurations
dkt_cfg = Dkt_Config()
code_dkt_cfg = Code_Dkt_Config()
qlc_dkt_cfg = Qlc_Dkt_Config()

# Loading general configurations
config = PreprocessConfig()


class Data_Reader():
    def __init__(self, file_path, maxstep=config.max_seq_len, numofques=config.n_ques):
        # Path to main sequences file, maximum sequence length and total number of questions
        self.file_path = file_path
        self.maxstep = maxstep
        self.numofques = numofques

        # Code paths information
        self.max_paths = 100
        self.path_dim = 384
        self.code_vector_size = self.max_paths * self.path_dim

        # Loading student splits to store student ids
        self.splits = np.load('../data/splits.npy', allow_pickle=True).tolist()
        self.students = self.splits["train"] + self.splits["test"]

    def get_data_dkt(self):
        # Preparing full sequence folder for dkt
        os.makedirs('../data/preprocessed/dkt', exist_ok=True)

        # Reading main sequences
        with open(self.file_path, 'r') as file:
            for s, lent, subs, ques, ans in itertools.zip_longest(*[file] * 5):
                s = s.strip().strip(',')
                lent = int(lent.strip().strip(','))
                ques = [int(q) for q in ques.strip().strip(',').split(',')]
                ans = [int(a) for a in ans.strip().strip(',').split(',')]

                # Preparing input vector
                temp = np.zeros(shape=[self.maxstep, 2 * self.numofques], dtype=np.float32)

                # Truncating sequences
                if lent >= self.maxstep:
                    steps = self.maxstep
                    extra = 0
                    ques = ques[-steps:]
                    ans = ans[-steps:]
                else:
                    steps = lent
                    extra = self.maxstep - steps

                # One-hot-encoding problem-correctness
                for j in range(steps):
                    if ans[j] == 1:
                        temp[j + extra][ques[j]] = 1
                    else:
                        temp[j + extra][ques[j] + self.numofques] = 1

                # Saving the complete student sequences to pytorch tensors
                tensor = torch.tensor(temp, dtype=torch.float32)
                torch.save(tensor, f'../data/preprocessed/dkt/{s}.pt')


    def get_data_code_dkt(self):
        # Preparing full sequence folder for code-dkt
        os.makedirs('../data/preprocessed/code-dkt', exist_ok=True)

        # Loading pretrained code path embeddings
        path_df = pd.read_parquet('../data/embedded_code.parquet')
        path_lookup = path_df.set_index('_id')['path_embeddings'].to_dict()

        # Reading main sequences
        with open(self.file_path, 'r') as file:
            for s, lent, subs, ques, ans in itertools.zip_longest(*[file] * 5):
                s = s.strip().strip(',')
                lent = int(lent.strip().strip(','))
                ques = [int(q) for q in ques.strip().strip(',').split(',')]
                ans = [int(a) for a in ans.strip().strip(',').split(',')]
                sub = [sub for sub in subs.strip().strip(',').split(',')]

                # Preparing input vector
                temp = np.zeros(shape=[self.maxstep, 2 * self.numofques + self.code_vector_size], dtype=np.float32)

                # Truncating sequences
                if lent >= self.maxstep:
                    steps = self.maxstep
                    extra = 0
                    ques = ques[-steps:]
                    ans = ans[-steps:]
                    sub = sub[-steps:]
                else:
                    steps = lent
                    extra = self.maxstep - steps

                # One-hot encoding problem-correctness
                for j in range(steps):
                    if ans[j] == 1:
                        temp[j + extra][ques[j]] = 1
                    else:
                        temp[j + extra][ques[j] + self.numofques] = 1

                    # Saving submission id
                    cid = sub[j]

                    # Collecting path embeddings for the submission
                    raw_features = path_lookup.get(cid).tolist()

                    # Padding submissions with a few path embeddings
                    if len(raw_features) < self.max_paths:
                        raw_features += [[0] * self.path_dim] * (self.max_paths - len(raw_features))
                    else:
                        # Truncate to the first 100 path embeddings if there are a lot of path embeddings
                        raw_features = raw_features[:self.max_paths]

                    features = np.array(raw_features, dtype=np.float32).reshape(-1)

                    # Adding the pretrained embeddings to the input vector
                    temp[j + extra][2 * self.numofques:] = features

                # Saving the complete student sequences to pytorch tensors
                tensor = torch.tensor(temp, dtype=torch.float32)
                torch.save(tensor, f'../data/preprocessed/code-dkt/{s}.pt')


    def get_data_qlc_dkt(self):
        # Creating Code-DKT base if not already done
        if not os.path.exists('../data/preprocessed/code-dkt'):
            self.get_data_code_dkt()

        # Preparing full sequence folder for code-dkt
        os.makedirs('../data/preprocessed/qlc-dkt', exist_ok=True)

        # Load QLC attempts
        attempts_df = pd.read_csv('../data/qlc_granular.tsv', sep='\t')

        labels = iter(self.splits)
        for train_l, test_l in zip(labels, labels):
            train_s = self.splits[train_l]
            test_s = self.splits[test_l]
            all_s = train_s + test_s

            train_attemps = attempts_df[attempts_df['user'].isin(train_s)].copy()
            grouped = train_attemps.groupby(['exercise_id', 'type_id']).agg(correct_sum=('is_correct', 'sum'),
                                                          qlc_count=('type_id', 'count')).reset_index()
            grouped['difficulty'] = np.round(1 - (grouped['correct_sum'] / grouped['qlc_count']), 4)
            difficulty_map = (
                grouped.groupby('exercise_id')
                .apply(lambda x: dict(zip(x['type_id'], x['difficulty'])), include_groups=False)
                .to_dict()
            )
            default_dif = grouped.groupby('type_id')['difficulty'].mean().to_dict()

            qlc_lookup = attempts_df[['_id', 'submissionId', 'type_id', 'is_correct', 'attempt_num', 'cumulative_hints', 'was_skip', 'duration_norm']].groupby('submissionId').apply(
                lambda x: x.to_dict(orient='records'),
                include_groups=False
            ).to_dict()

            # ---- Build tensors from seqs.csv ----
            with open(self.file_path, 'r') as file:
                for s, lent, subs, ques, ans in itertools.zip_longest(*[file] * 5):
                    s = s.strip().strip(',')
                    lent = int(lent.strip().strip(','))
                    ques = [int(q) for q in ques.strip().strip(',').split(',')]
                    ans = [int(a) for a in ans.strip().strip(',').split(',')]
                    sub = [sub for sub in subs.strip().strip(',').split(',')]

                    if s in all_s:
                        # Creating input vector
                        temp = np.zeros((self.maxstep, qlc_dkt_cfg.qlc_dim), dtype=np.float32)

                        # Truncating sequences (must match code-dkt logic)
                        if lent >= self.maxstep:
                            steps = self.maxstep
                            extra = 0
                            ques = ques[-steps:]
                            ans = ans[-steps:]
                            sub = sub[-steps:]
                        else:
                            steps = lent
                            extra = self.maxstep - steps

                        for j in range(steps):
                            row_idx = j + extra
                            cid = sub[j]  # submission id

                            # ---- QLC per-submission features with split-dependent difficulty ----
                            qlc_data = qlc_lookup.get(cid)

                            if qlc_data:
                                qlc_vec = []
                                att_count = 0

                                for qlc_num in range(qlc_dkt_cfg.max_num_qlc):
                                    for att_num in range(qlc_dkt_cfg.max_num_attempts):
                                        att = att_num + 1

                                        try:
                                            t_att_num = qlc_data[att_count]['attempt_num']
                                            if att == t_att_num:
                                                data = qlc_data[att_count]

                                                attempt_num = data['attempt_num']
                                                type_id = data['type_id']
                                                is_correct = data['is_correct']
                                                hints = data['cumulative_hints']
                                                duration_norm = data['duration_norm']
                                                skip = data['was_skip']

                                                d_m = difficulty_map.get(ques[j], default_dif)
                                                dif = d_m.get(type_id, np.mean(list(d_m.values())))

                                                qlc_vec += [attempt_num] + [type_id] + [is_correct] + [hints] + [
                                                    dif] + [duration_norm] + [skip]

                                                att_count += 1

                                            else:
                                                qlc_vec += [0] * qlc_dkt_cfg.attempt_dim_qlc


                                        except IndexError:
                                            qlc_vec += [0] * qlc_dkt_cfg.attempt_dim_qlc


                                temp[row_idx][:len(qlc_vec)] = qlc_vec

                        # Saving the complete student sequences to pytorch tensors
                        tensor = torch.tensor(temp, dtype=torch.float32)
                        os.makedirs(f"../data/preprocessed/qlc-dkt/train-{test_l}", exist_ok=True)
                        torch.save(tensor, f"../data/preprocessed/qlc-dkt/train-{test_l}/{s}.pt")


#dr = Data_Reader('../data/seqs.csv', config.max_seq_len, config.n_ques)
#dr.get_data_dkt()
#dr.get_data_code_dkt()
#dr.get_data_qlc_dkt()