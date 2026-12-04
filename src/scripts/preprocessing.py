from utils import *
from config import PreprocessConfig

def main():
    # Saving general configurations
    config = PreprocessConfig()

    # Reading main dataframe
    code_df = pd.read_json('../data/raw/anoncode.json')[['_id', 'date', 'user', 'exercise', 'code', 'points', 'module']]
    print(f"{code_df['user'].nunique()} unique students and {code_df.shape[0]} submissions before cleaning.")

    # Preprocessing main dataframe
    code_df = preprocess(code_df, config)
    print(f"\n{code_df['user'].nunique()} unique students and {code_df.shape[0]} submissions after cleaning.")

    # Getting the list of unique students and problems
    students = list(code_df['user'].unique())
    problems = list(code_df['exercise'].unique())
    print(f"\nThere are {len(problems)} unique problems.")

    # Generating problem ids
    problem_ids = {problem: idx for idx, problem in enumerate(problems)}

    # Building student sequences
    seqs = {}

    # Creating an interaction sequence for each student
    for s in students:
        seqs[s] = {}
        s_df = code_df[code_df['user'] == s].sort_values(by='date')

        # Storing the total number of interactions, sequence of problem ids, correctness sequence, and the sequence of submission ids
        seqs[s]['length'] = s_df.shape[0]
        seqs[s]['problems'] = s_df['exercise'].apply(lambda x: str(problem_ids[x])).tolist()
        seqs[s]['correctness'] = s_df['correctness'].apply(lambda x: str(x)).tolist()
        seqs[s]['id'] = s_df['_id'].tolist()

    # Creating student-wise splits for train, test and validation
    splits = create_splits(code_df, config.test_size, config.val_size, config.n_folds)

    # Saving splits
    np.save('../data/splits.npy', splits)

    print(f"\nHold out sets")
    print(f"Train set: {len(splits['train'])} students")
    print(f"Test set: {len(splits['test'])} students.")

    print(f"\nStratified Monte Carlo CV sets")
    print(f"Train set: {len(splits['train_fold_0'])} students")
    print(f"Validation set: {len(splits['val_fold_0'])} students")

    # Saving 5 block sequences to a csv file
    with open('../data/seqs.csv', 'w') as file:
        write_file(file, seqs, students)

if __name__ == "__main__":
    main()