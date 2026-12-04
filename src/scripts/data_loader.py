import os
import numpy as np
import torch
import torch.utils.data as Data

from readdata import Data_Reader
from config import *

# Loading general configurations
config = PreprocessConfig()

# This function loads the saved tensors for a particular model for the designated students
def load_tensors_into_memory(student_ids, folder):
    # Defining the folder where the data is stored
    tensor_list = []

    for s_id in student_ids:
        # The file path for a specific student
        file_path = os.path.join(folder, f"{s_id}.pt")

        # Load the individual student tensor
        t = torch.load(file_path, weights_only=True)

        # Adding tensor to the tensor list
        tensor_list.append(t)

    # Stacking the list of 2D tensors into a 3D tensor (s, i, temp)
    stacked_tensor = torch.stack(tensor_list)

    return stacked_tensor

# This function assembles the student sequences into training and val/test
def read_data(model_name, data_split, splits, fold, batch_size):
    # Defining student ids for training and val/test
    if data_split == 'train-test':
        train_s = splits['train']
        test_s = splits['test']

    elif data_split == 'train-val':
        train_s = splits[f"train_fold_{str(fold)}"]
        test_s = splits[f"val_fold_{str(fold)}"]
    else:
        raise ValueError(f"Unknown data_split: {data_split}")

    if model_name == 'qlc-dkt':
        folder_code = f"../data/preprocessed/code-dkt"
        folder_qlc = f"../data/preprocessed/qlc-dkt/{data_split}"
        if data_split == 'train-val':
            folder_qlc += f"_fold_{str(fold)}"

        # Loading code sequences
        dtrain_code = load_tensors_into_memory(train_s, folder_code)
        dtest_code = load_tensors_into_memory(test_s, folder_code)

        dtrain_qlc = load_tensors_into_memory(train_s, folder_qlc)
        dtest_qlc = load_tensors_into_memory(test_s, folder_qlc)

        dtrain = torch.cat((dtrain_code, dtrain_qlc), dim=-1)
        dtest = torch.cat((dtest_code, dtest_qlc), dim=-1)

    else:
        folder = f"../data/preprocessed/{model_name}"
        # Loading the data to create the train val/test set and print the shapes
        dtrain = load_tensors_into_memory(train_s, folder)
        dtest = load_tensors_into_memory(test_s, folder)

    print(f"Train shape: {dtrain.shape}")
    print(f"Test shape: {dtest.shape}")

    # Creating the pytorch DataLoaders with a designated batch size
    train_loader = Data.DataLoader(dtrain, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    test_loader = Data.DataLoader(dtest, batch_size=batch_size, shuffle=False, num_workers=4, persistent_workers=True)

    return train_loader, test_loader


def get_data_loader(batch_size, num_of_questions, max_step, fold, model_name, data_split):
    # Defining fold as None if in the train-test split
    if data_split == 'train-test':
        fold = None

    # Checking if the student tensors exist for the selected model and creating them if necessary
    if not os.path.exists(f"../data/preprocessed/{model_name}"):
        dr = Data_Reader('../data/seqs.csv', max_step, num_of_questions)
        if model_name == 'dkt':
            print('oi')
            dr.get_data_dkt()
        elif model_name == 'code-dkt':
            dr.get_data_code_dkt()
        elif model_name == 'qlc-dkt':
            dr.get_data_qlc_dkt()

    # Loading student-wise data splits
    splits = np.load('../data/splits.npy', allow_pickle=True).tolist()

    # Creating the train and test loaders depending on the model and the data split
    train_loader, test_loader = read_data(model_name, data_split, splits, fold, batch_size)

    return train_loader, test_loader
