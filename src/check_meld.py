import pandas as pd, os

DATA_ROOT = "C:/Users/LOQ/Downloads/erc_gnn/data/MELD"

SPLIT_CONFIG = {
    'train': 'train/train_splits',
    'dev': 'dev/dev_splits_complete',
    'test': 'test/output_repeated_splits_test'
}

for split, subpath in SPLIT_CONFIG.items():
    csv_path = f"{DATA_ROOT}/raw/{split}_sent_emo.csv"
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        continue
        
    csv = pd.read_csv(csv_path)
    total = len(csv)
    found = 0
    missing = []

    for _, row in csv.iterrows():
        path = f"{DATA_ROOT}/videos/{subpath}/dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
        if os.path.exists(path):
            found += 1
        else:
            missing.append(path)

    print(f"{split:5s}: {found}/{total} files found")
    if missing:
        print(f"{len(missing)} files missing, example: {missing[0]}")
