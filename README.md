# KT-QLC Thesis Repo

Welcome to the **KT-QLC Thesis Repo**. This repository contains a Deep Knowledge Tracing (DKT) framework implemented in PyTorch Lightning, tailored specifically for programming education. It explores the effectiveness of incorporating code embeddings and Question-Level Content (QLC) features (such as hints, attempt durations, and skips) into standard Knowledge Tracing models.

---

## 🚀 Supported Models

This repository supports three primary Knowledge Tracing models:
1. **DKT (`dkt`)**: The standard Deep Knowledge Tracing model using basic problem-correctness interactions.
2. **Code-DKT (`code-dkt`)**: An extension of DKT that incorporates code path embeddings (`embedded_code.parquet`) using an attention mechanism to capture the semantic meaning of student submissions.
3. **QLC-DKT (`qlc-dkt`)**: The most advanced model, combining Code-DKT features with granular Question-Level Content (QLC) metadata such as hint usage, skip actions, and interaction duration.

Note: QLC-DKT is the proposed model (because it is an extention of Code-DKT, I refer to it in my thesis as QLC-CDKT)

---

## 📁 Repository Structure

* **`run.py`**: The main entry point for running model training and evaluation experiments.
* **`config.py`**: Contains all hyperparameter configurations for data preprocessing and the three models (e.g., learning rates, batch sizes, hidden dimensions).
* **`preprocessing.py`**: Cleans the raw JSON code submissions, generates problem IDs, builds basic student interaction sequences, and creates stratified data splits.
* **`qlc_feature_extractor.py`**: Processes granular QLC data to extract features like hint usage, time spent (duration), attempt counts, and skipped questions.
* **`readdata.py`**: Converts raw sequence strings into padded PyTorch tensors (`.pt`) for `dkt`, `code-dkt`, and `qlc-dkt`. 
* **`data_loader.py`**: Handles loading the generated tensors into PyTorch `DataLoaders` based on the specified data split and folds.
* **`utils.py`**: Utility functions for data preprocessing, reproducible seeding, sequence generation, and granular evaluation metrics (AUC, F1, Recall, Precision, Accuracy).
* **`models/`**: Contains the PyTorch Lightning module definitions (`dkt_lightening.py`, `code_dkt_lightening.py`, and `qlc_dkt_lightening.py`).

---

## ⚙️ Installation & Setup

Ensure you have Anaconda or Miniconda installed, then run:

```bash
# Create the environment from the provided yaml (or install manually)
conda env create -f environment.yml
conda activate <your_env_name>

# Install the package locally
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

---

## 📊 Data Pipeline

Before training, you must process the raw data and build the PyTorch tensors.

1. **Place Raw Data**: Ensure your raw data files (`anoncode.json`, `anonqlc.json`, and `embedded_code.parquet`) are placed in `data/raw/` or `data/` as expected by the scripts.
2. **Preprocess Code Interactions**:
   ```bash
   python preprocessing.py
   ```
   *This outputs `seqs.csv` and `splits.npy` in the `data/` folder.*
3. **Extract QLC Features**:
   ```bash
   python qlc_feature_extractor.py
   ```
   *This outputs `qlc_granular.tsv`.*
4. **Tensor Generation**: The `.pt` tensors are automatically generated via `readdata.py` the first time you invoke a model in `run.py`.

---

## 🧠 Training & Evaluation

The training framework is powered by PyTorch Lightning and supports Cross-Validation and standard Train/Test splits.

### Running an Experiment

Use `run.py` to train and evaluate a model. 

**Arguments**:
* `--model_name`: Choose from `[dkt, code-dkt, qlc-dkt]`. (Default: `dkt`)
* `--data_split`: Choose the evaluation strategy `[train-test, train-val]`. (Default: `train-test`)

**Examples**:
```bash
# Run standard DKT using the train-test holdout split
python run.py --model_name dkt --data_split train-test

# Run Code-DKT using stratified Monte Carlo cross-validation
python run.py --model_name code-dkt --data_split train-val

# Run QLC-DKT using the train-test holdout split
python run.py --model_name qlc-dkt --data_split train-test
```

### Results
The framework aggregates performance metrics across all folds (or runs). Checkpoints and metric reports are automatically saved in the `checkpoints/<model_name>/<data_split>/` directory:
* `average_metrics.csv`: The aggregated overall model metrics.
* `average_exercise_metrics.csv`: The granular performance broken down by individual exercise IDs.

---

## 🔧 Configuration Configuration

All model hyperparameters are pre-tuned and stored in `config.py`. You can adjust:
* `PreprocessConfig`: Max sequence lengths, min interactions, validation sizes, and folds.
* `Dkt_Config` / `Code_Dkt_Config` / `Qlc_Dkt_Config`: Learning rates, batch sizes, hidden layers, epochs, and QLC-specific dimensions.

---
