
import os
import pandas as pd
import numpy as np
import sys

# Add current dir to path to import src
sys.path.append(os.getcwd())

from src.dataset_meld import parse_meld, LABEL_MAP

def diagnose():
    data_root = "C:/Users/LOQ/Downloads/erc_gnn/data/MELD"
    feat_dir = "C:/Users/LOQ/Downloads/erc_gnn/data/features/meld"
    
    # Load original CSVs to see original lengths
    total_original = 0
    lengths = {}
    for split in ['train', 'dev', 'test']:
        csv_path = os.path.join(data_root, 'raw', f'{split}_sent_emo.csv')
        if not os.path.exists(csv_path):
            print(f"File not found: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        print(f"Original {split} length: {len(df)}")
        lengths[split] = len(df)
        total_original += len(df)
    
    print(f"Total original utterances: {total_original}")
    
    # Load features
    try:
        text_all = np.load(os.path.join(feat_dir, 'text_feat.npy'))
        print(f"text_feat.npy shape: {text_all.shape}")
    except Exception as e:
        print(f"Error loading features: {e}")
        return
    
    # Run parse_meld
    print("\nRunning parse_meld...")
    train_df, dev_df, test_df = parse_meld(data_root)
    print(f"Parsed train length: {len(train_df)}")
    print(f"Parsed dev length: {len(dev_df)}")
    print(f"Parsed test length: {len(test_df)}")
    total_parsed = len(train_df) + len(dev_df) + len(test_df)
    print(f"Total parsed utterances: {total_parsed}")
    
    if total_original != text_all.shape[0]:
        print(f"WARNING: text_feat.npy size ({text_all.shape[0]}) does not match total original utterances ({total_original})!")
    
    if total_original != total_parsed:
        print("CRITICAL: Drop detected! If features were sliced blindly, indices are shifted.")
        print(f"Drops: {total_original - total_parsed}")

if __name__ == "__main__":
    diagnose()
