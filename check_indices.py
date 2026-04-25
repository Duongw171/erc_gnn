"""Quick check: Are feature indices correct for train/dev/test split?"""
import os, numpy as np
from src.utils import load_config
from src.dataset_meld import parse_meld, LABEL_MAP

cfg = load_config('config/config.yaml')
cfg['dataset']['emotions'] = list(LABEL_MAP.keys())

train_df, dev_df, test_df = parse_meld(cfg['paths']['meld_root'])

print(f"train index: {train_df.index.min()} - {train_df.index.max()} (len={len(train_df)})")
print(f"dev   index: {dev_df.index.min()} - {dev_df.index.max()} (len={len(dev_df)})")
print(f"test  index: {test_df.index.min()} - {test_df.index.max()} (len={len(test_df)})")

feat_dir = cfg['paths']['features_dir']
text = np.load(os.path.join(feat_dir, 'text_feat.npy'))
print(f"\nTotal features: {text.shape[0]}")
print(f"Total samples:  {len(train_df) + len(dev_df) + len(test_df)}")

# Check: do train/dev/test indices overlap?
train_set = set(train_df.index)
dev_set   = set(dev_df.index)
test_set  = set(test_df.index)
print(f"\nOverlap train-dev:  {len(train_set & dev_set)}")
print(f"Overlap train-test: {len(train_set & test_set)}")
print(f"Overlap dev-test:   {len(dev_set & test_set)}")

# Check: are all indices within feature bounds?
max_idx = max(train_df.index.max(), dev_df.index.max(), test_df.index.max())
print(f"\nMax index needed: {max_idx}")
print(f"Features available: {text.shape[0]}")
print(f"Index out of bound? {max_idx >= text.shape[0]}")

# Check: are features actually different between splits?
train_feat = text[train_df.index]
dev_feat   = text[dev_df.index]
test_feat  = text[test_df.index]
print(f"\nTrain feat mean: {train_feat.mean():.6f}")
print(f"Dev   feat mean: {dev_feat.mean():.6f}")
print(f"Test  feat mean: {test_feat.mean():.6f}")

# Check how features were built - were they ordered by split? 
# If so, train=0..9988, dev=9989..11096, test=11097..13706
print(f"\nExpected consecutive layout:")
print(f"  train: 0 - {len(train_df)-1}")
print(f"  dev:   {len(train_df)} - {len(train_df)+len(dev_df)-1}")
print(f"  test:  {len(train_df)+len(dev_df)} - {len(train_df)+len(dev_df)+len(test_df)-1}")
