import os
import pandas as pd

class PreprocessConfig:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.project_dir, "data")

        self.n_ques = 112
        self.min_student_subs = 20
        self.max_seq_len = 128
        self.test_size = 0.2
        self.val_size = 0.25
        self.n_folds = 10
        self.runs = 10
        self.module_filter = ['m1', 'm2', 'm3', 'm4', 'm5', 'm6']

# Tuned
class Dkt_Config:
    def __init__(self):
        self.lr = 0.001
        self.bs = 64
        self.epochs = 54
        self.hidden = 64
        self.layers = 1

# Tuned
class Code_Dkt_Config:
    def __init__(self):
        self.lr = 0.0001
        self.bs = 32
        self.epochs = 69
        self.hidden = 256
        self.layers = 1

        self.transform_dim = 664

# Tuned
class Qlc_Dkt_Config:
    def __init__(self):
        self.lr = 0.0001
        self.bs = 32
        self.epochs = 63
        self.hidden = 256
        self.layers = 1

        self.transform_dim = 664

        self.qlc_layers = 3
        self.qlc_dropout = 0.0

        self.max_num_qlc = 4
        self.max_num_attempts = 4
        self.attempt_dim_qlc = 7
        self.qlc_dim = self.attempt_dim_qlc * self.max_num_attempts * self.max_num_qlc
