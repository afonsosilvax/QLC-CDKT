import pandas as pd
import numpy as np

from utils import preprocess
from config import PreprocessConfig

def check_for_hint(row):
    # Convert attempt to string to safely match the 'option' string value
    student_attempt = str(row['attempt'])
    options_list = row['options']

    # Safety check: if options is somehow null or not a list, return 0
    if not isinstance(options_list, list):
        return 0

    # Loop through the options to find the one the student selected
    for opt in options_list:
        if opt.get('option') == student_attempt:
            # If 'feedback' exists in this option, they saw a hint
            if 'feedback' in opt:
                return 1
            else:
                return 0

    # If no match is found, assume 0
    return 0

def main():
    config = PreprocessConfig()

    # Reading data
    code_df = pd.read_json('../data/raw/anoncode.json')[['_id', 'date', 'user', 'exercise', 'points', 'module']]
    qlc_df = pd.read_json('../data/raw/anonqlc.json')

    # Preprocessing dataframe
    code_df = preprocess(code_df, config)

    # Creating problem ids
    problems = list(code_df['exercise'].unique())
    problem_ids = {problem: idx for idx, problem in enumerate(problems)}
    code_df['exercise_id'] = code_df['exercise'].apply(lambda x: str(problem_ids[x]))

    # Filter course/module if specified
    if config.module_filter:
        qlc_df = qlc_df[qlc_df['module'].isin(config.module_filter)].copy()

    # Extracting the information from the QLC dataframe
    qlc_df['_id'] = qlc_df['_id'].apply(lambda x: x['$oid'])
    qlc_df['submissionId'] = qlc_df['submissionId'].apply(lambda x: x['$oid'])

    # Flagging skipped qlc's
    qlc_df['was_skip'] = qlc_df['attempts'].apply(lambda x: 1 if len(x) == 0 else 0)

    # Create a mask for the skipped rows
    mask = qlc_df['was_skip'] == 1
    # Apply a lambda function row-by-row (axis=1) to the filtered dataframe
    qlc_df.loc[mask, 'attempts'] = qlc_df[mask].apply(
        lambda row: [{'answer': ['SKIPPED'], 'answerDate': row['generationDate']}],
        axis=1
    )

    qlc_df['generationDate'] = qlc_df['generationDate'].apply(lambda x: x['$date'])

    # Converting qlc generation date to datetime format
    qlc_df['generationDate'] = pd.to_datetime(qlc_df['generationDate'])

    # Creating unique id for qlc types
    qlc_types = list(qlc_df['questionType'].unique())
    type_ids = {qlc: idx for idx, qlc in enumerate(qlc_types)}
    qlc_df['type_id'] = qlc_df['questionType'].apply(lambda x: str(type_ids[x]))

    # Merging with main dataframe to get more information
    qlc_df = qlc_df.merge(code_df[['_id', 'user', 'exercise_id']].rename(columns={'_id': 'submissionId'}),
                          on='submissionId', how='inner').copy()

    attempts_df = qlc_df[
        ['_id', 'submissionId', 'user', 'exercise_id', 'type_id', 'options', 'correct', 'attempts', 'was_skip',
         'generationDate']].copy()

    attempts_df['has_qlc'] = 1

    # If a row had 3 attempts in the list, it will now become 3 separate rows.
    granular_df = attempts_df.explode('attempts')

    granular_df['attempt'] = granular_df['attempts'].apply(lambda x: x['answer'][0])
    granular_df['date'] = granular_df['attempts'].apply(lambda x: x['answerDate']['$date'])
    granular_df['date'] = pd.to_datetime(granular_df['date'])

    granular_df['correct'] = granular_df['correct'].apply(lambda x: x[0])

    granular_df = granular_df.sort_values(by=['user', 'generationDate', 'date'])
    granular_df['attempt_num'] = granular_df.groupby('_id').cumcount() + 1

    # We wrap the comparison in parenthesis and use .astype(int) to convert True/False to 1/0
    granular_df['is_correct'] = (granular_df['attempt'] == granular_df['correct']).astype(int)

    # Calculate the hint usage using our helper function
    granular_df['hint_seen'] = granular_df.apply(check_for_hint, axis=1)
    granular_df['cumulative_hints'] = granular_df.groupby('_id')['hint_seen'].cumsum()

    granular_df['prev_date'] = granular_df.groupby('_id')['date'].shift(1)
    granular_df['prev_date'] = granular_df['prev_date'].fillna(granular_df['generationDate']).copy()

    # Calculate the duration in seconds
    granular_df['duration'] = (granular_df['date'] - granular_df['prev_date']).dt.total_seconds()

    # Cap extreme outliers to 15 minutes (900 seconds)
    granular_df['duration'] = granular_df['duration'].clip(upper=900).copy()

    # Log-transform safely: ln(duration + 1)
    granular_df['duration_log'] = np.log1p(granular_df['duration'])

    # The maximum possible value is now np.log1p(900)
    max_log_val = np.log1p(900)
    granular_df['duration_norm'] = granular_df['duration_log'] / max_log_val

    # Drop the 'correct' and 'attempts' columns if you only want the final granularity
    granular_df = granular_df[
        ['_id', 'submissionId', 'user', 'date', 'generationDate', 'type_id', 'is_correct', 'exercise_id', 'was_skip',
         'cumulative_hints', 'attempt_num', 'duration_norm']]

    # Reset the index since exploding creates duplicate index numbers from the original dataframe
    granular_df.reset_index(drop=True, inplace=True)

    granular_df.to_csv('../data/qlc_granular.tsv', sep="\t", header=True, index=False)


if __name__ == "__main__":
    main()