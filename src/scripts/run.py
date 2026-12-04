import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from data_loader import get_data_loader

import warnings

warnings.filterwarnings("ignore")

import argparse

from models.dkt_lightening import DKTLightningModel
from models.code_dkt_lightening import CodeDKTLightningModel
from models.qlc_dkt_lightening import QlcDKTLightningModel
from utils import setup_seed
from config import *

import pandas as pd

torch.set_float32_matmul_precision('high')


def main(model_name, data_split):
    config = PreprocessConfig()

    dkt_cfg = Dkt_Config()
    code_dkt_cfg = Code_Dkt_Config()
    qlc_dkt_cfg = Qlc_Dkt_Config()

    folds = 0
    all_fold_metrics = []  # List to store results of each fold

    if data_split == 'train-test':
        folds = config.runs

    elif data_split == 'train-val':
        folds = config.n_folds

    for fold in range(folds):
        setup_seed(fold)
        torch.cuda.empty_cache()

        if data_split == 'train-test':
            print("----", fold, "-th run----")

        elif data_split == 'train-val':
            print("----", fold, "-th train-validation fold----")

        if model_name == 'dkt':
            train_loader, test_loader = get_data_loader(dkt_cfg.bs, config.n_ques, config.max_seq_len, fold, model_name,
                                                        data_split)

            '''

            sample_batch = next(iter(train_loader))
            print(
                f"[DEBUG] Sample batch shape: {sample_batch.shape}, min/max: {sample_batch.min():.3f}/{sample_batch.max():.3f}")

            '''

            model = DKTLightningModel(config.n_ques * 2,
                                      dkt_cfg.hidden,
                                      dkt_cfg.layers,
                                      config.n_ques,
                                      dkt_cfg.lr,
                                      config,
                                      class_weights=[4.0, 1.0])

            model.hparams.model_name = model_name
            model.hparams.data_split = data_split
            model.hparams.fold = fold

            ckpt_dir = f"checkpoints/{model_name}/{data_split}/fold_{fold}"
            checkpoint_callback = ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="last",
                save_top_k=0,  # do not keep any "best" checkpoints
                save_last=True  # keep only the last epoch checkpoint
            )

            # Initialize Trainer (Handles epochs, GPUs, progress bars)
            trainer = pl.Trainer(
                max_epochs=dkt_cfg.epochs,
                accelerator='auto',
                devices=1,
                deterministic=True,
                callbacks=[checkpoint_callback],
                logger=False
            )

            expected_ckpt_path = os.path.join(ckpt_dir, "last.ckpt")

            # Check if checkpoint exists to skip training
            if not os.path.exists(expected_ckpt_path):
                trainer.fit(model, train_dataloaders=train_loader)

            test_results = trainer.test(model, dataloaders=test_loader, ckpt_path=expected_ckpt_path)

            all_fold_metrics.append(test_results)


        elif model_name == 'code-dkt':
            train_loader, test_loader = get_data_loader(code_dkt_cfg.bs, config.n_ques, config.max_seq_len, fold,
                                                        model_name,
                                                        data_split)

            '''

            sample_batch = next(iter(train_loader))
            print(
                f"[DEBUG] Sample batch shape: {sample_batch.shape}, min/max: {sample_batch.min():.3f}/{sample_batch.max():.3f}")

            '''

            model = CodeDKTLightningModel(
                config.n_ques * 2,
                code_dkt_cfg.hidden,
                code_dkt_cfg.layers,
                code_dkt_cfg.transform_dim,
                config.n_ques,
                code_dkt_cfg.lr,
                config,
                class_weights=[4.0, 1.0]
            )

            model.hparams.model_name = model_name
            model.hparams.data_split = data_split
            model.hparams.fold = fold

            ckpt_dir = f"checkpoints/{model_name}/{data_split}/fold_{fold}"
            checkpoint_callback = ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="last",
                save_top_k=0,  # do not keep any "best" checkpoints
                save_last=True  # keep only the last epoch checkpoint
            )

            # Initialize Trainer (Handles epochs, GPUs, progress bars)
            trainer = pl.Trainer(
                max_epochs=code_dkt_cfg.epochs,
                accelerator='auto',
                devices=1,
                deterministic=True,
                callbacks=[checkpoint_callback],
                logger=False
            )

            expected_ckpt_path = os.path.join(ckpt_dir, "last.ckpt")

            # Check if checkpoint exists to skip training
            if not os.path.exists(expected_ckpt_path):
                trainer.fit(model, train_dataloaders=train_loader)

            test_results = trainer.test(model, dataloaders=test_loader, ckpt_path=expected_ckpt_path)

            all_fold_metrics.append(test_results)


        elif model_name == 'qlc-dkt':
            train_loader, test_loader = get_data_loader(qlc_dkt_cfg.bs, config.n_ques, config.max_seq_len, fold,
                                                        model_name,
                                                        data_split)

            '''

            sample_batch = next(iter(train_loader))
            print(
                f"[DEBUG] Sample batch shape: {sample_batch.shape}, min/max: {sample_batch.min():.3f}/{sample_batch.max():.3f}")

            '''

            model = QlcDKTLightningModel(
                config.n_ques * 2,
                qlc_dkt_cfg.hidden,
                qlc_dkt_cfg.layers,
                qlc_dkt_cfg.transform_dim,
                config.n_ques,
                qlc_dkt_cfg.lr,
                qlc_dkt_cfg.qlc_layers,
                qlc_dkt_cfg.qlc_dropout,
                config,
                class_weights=[4.0, 1.0]
            )

            model.hparams.model_name = model_name
            model.hparams.data_split = data_split
            model.hparams.fold = fold

            ckpt_dir = f"checkpoints/{model_name}/{data_split}/fold_{fold}"
            checkpoint_callback = ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="last",
                save_top_k=0,  # do not keep any "best" checkpoints
                save_last=True  # keep only the last epoch checkpoint
            )

            # Initialize Trainer (Handles epochs, GPUs, progress bars)
            trainer = pl.Trainer(
                max_epochs=qlc_dkt_cfg.epochs,
                accelerator='auto',
                devices=1,
                deterministic=True,
                callbacks=[checkpoint_callback],
                logger=False
            )

            expected_ckpt_path = os.path.join(ckpt_dir, "last.ckpt")

            # Check if checkpoint exists to skip training
            if not os.path.exists(expected_ckpt_path):
                trainer.fit(model, train_dataloaders=train_loader)

            test_results = trainer.test(model, dataloaders=test_loader, ckpt_path=expected_ckpt_path)

            all_fold_metrics.append(test_results)


    # Only the coordinator process should aggregate and save
    if trainer.is_global_zero:
        flat_metrics = [m for sublist in all_fold_metrics for m in sublist]
        df = pd.DataFrame(flat_metrics)
        averages = df.mean().to_frame(name='Average Value')

        print("\n--- Final Aggregated Results ---")
        print(averages.to_markdown())

        # Save metrics next to checkpoints
        results_dir = f"checkpoints/{model_name}/{data_split}"
        os.makedirs(results_dir, exist_ok=True)

        # Per-fold raw results
        df.to_csv(os.path.join(results_dir, "all_folds_metrics.csv"), index=False)

        # Averaged results
        averages.to_csv(os.path.join(results_dir, "average_metrics.csv"))

        exercise_dfs = []

        for fold in range(folds):
            exercise_path = os.path.join(results_dir, f"exercise_metrics_fold_{fold}.csv")
            if os.path.exists(exercise_path):
                df_ex = pd.read_csv(exercise_path)
                exercise_dfs.append(df_ex)

        if exercise_dfs:
            all_exercises = pd.concat(exercise_dfs, ignore_index=True)
            all_exercises.to_csv(os.path.join(results_dir, "all_folds_exercise_metrics.csv"), index=False)

            exercise_average = (
                all_exercises
                .groupby("exercise_id")[[
                    "auc", "f1", "recall", "precision", "acc",
                    "first_auc", "first_f1", "first_recall", "first_precision", "first_acc"
                ]]
                .mean()
                .reset_index()
            )

            exercise_average.to_csv(
                os.path.join(results_dir, "average_exercise_metrics.csv"),
                index=False
            )

        else:
            print("No per-exercise metric files were found.")



if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--model_name",
        type=str,
        default="dkt",
        help="The model that will be trained and evaluated. \
            Choose between [dkt, code-dkt, qlc-dkt]. \
            The default model is dkt."
    )
    arg_parser.add_argument(
        "--data_split",
        type=str,
        default="train-test",
        help="The data partitioning strategy for training and evaluating the model. \
            Choose between [train-test, train-val]. \
            The default option is train-test."
    )
    args = arg_parser.parse_args()

    main(args.model_name, args.data_split)