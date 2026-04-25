"""
diagnose.py - Check why models only predict 'neutral'
"""
import os
import numpy as np
import torch
from src.utils import load_config
from src.dataset_meld import parse_meld, build_all_graphs_meld, LABEL_MAP, LABEL_NAMES

cfg = load_config('config/config.yaml')
cfg['dataset']['emotions'] = list(LABEL_MAP.keys())

# 1. Check feature quality
feat_dir = cfg['paths']['features_dir']
text  = np.load(os.path.join(feat_dir, 'text_feat.npy'))
audio = np.load(os.path.join(feat_dir, 'audio_feat.npy'))
video = np.load(os.path.join(feat_dir, 'video_feat.npy'))

print("=" * 60)
print("1. FEATURE STATISTICS")
print("=" * 60)
for name, feat in [('text', text), ('audio', audio), ('video', video)]:
    print(f"\n{name}: shape={feat.shape}")
    print(f"  mean={feat.mean():.6f}  std={feat.std():.6f}")
    print(f"  min={feat.min():.6f}   max={feat.max():.6f}")
    print(f"  % zeros: {(feat == 0).mean()*100:.2f}%")
    print(f"  % NaN:   {np.isnan(feat).sum()}")
    print(f"  % Inf:   {np.isinf(feat).sum()}")
    # Check if all rows are the same (constant features)
    row_std = feat.std(axis=1)
    print(f"  row std: mean={row_std.mean():.6f}  min={row_std.min():.6f}  max={row_std.max():.6f}")
    # Check if many rows are identical
    unique_rows = len(np.unique(feat, axis=0))
    print(f"  unique rows: {unique_rows} / {feat.shape[0]}")

# 2. Check label distribution
print("\n" + "=" * 60)
print("2. LABEL DISTRIBUTION")
print("=" * 60)
train_df, dev_df, test_df = parse_meld(cfg['paths']['meld_root'])

for name, df in [('train', train_df), ('dev', dev_df), ('test', test_df)]:
    counts = df['emotion'].value_counts()
    total = len(df)
    print(f"\n{name} ({total} samples):")
    for emo in LABEL_NAMES:
        n = counts.get(emo, 0)
        print(f"  {emo:<12}: {n:5d}  ({n/total*100:5.1f}%)")

# 3. Check class weights effect
print("\n" + "=" * 60)
print("3. CLASS WEIGHTS ANALYSIS")
print("=" * 60)
from sklearn.utils.class_weight import compute_class_weight
labels_np = train_df['emotion'].map(LABEL_MAP).values
weights = compute_class_weight('balanced', classes=np.arange(7), y=labels_np)
print("Class weights (balanced):")
for emo, w in zip(LABEL_NAMES, weights):
    print(f"  {emo:<12}: {w:.4f}")
print(f"\nMax/Min weight ratio: {weights.max()/weights.min():.1f}x")

# 4. Check concatenated feature scale
print("\n" + "=" * 60)
print("4. CONCATENATED FEATURE SCALE")
print("=" * 60)
concat = np.concatenate([text, audio, video], axis=1)
t_norm = np.linalg.norm(text, axis=1).mean()
a_norm = np.linalg.norm(audio, axis=1).mean()
v_norm = np.linalg.norm(video, axis=1).mean()
print(f"  text  L2 norm mean: {t_norm:.4f}")
print(f"  audio L2 norm mean: {a_norm:.4f}")
print(f"  video L2 norm mean: {v_norm:.4f}")
print(f"  => video dominates by {v_norm/t_norm:.1f}x over text, {v_norm/a_norm:.1f}x over audio")

# 5. Check feature variance per class
print("\n" + "=" * 60)
print("5. FEATURE DISCRIMINABILITY (per-class mean distance)")
print("=" * 60)
labels = train_df['emotion'].map(LABEL_MAP).values
# Use text features as they should be most informative
for feat_name, feat_data in [('text', text), ('audio', audio), ('video', video)]:
    train_feat = feat_data[:len(train_df)]
    class_means = []
    for c in range(7):
        mask = labels == c
        if mask.sum() > 0:
            class_means.append(train_feat[mask].mean(axis=0))
        else:
            class_means.append(np.zeros(feat_data.shape[1]))
    class_means = np.array(class_means)
    
    # Compute pairwise distances between class centroids
    from scipy.spatial.distance import pdist
    dists = pdist(class_means, metric='cosine')
    print(f"\n{feat_name}:")
    print(f"  Mean inter-class cosine distance: {dists.mean():.6f}")
    print(f"  Min  inter-class cosine distance: {dists.min():.6f}")
    print(f"  Max  inter-class cosine distance: {dists.max():.6f}")

# 6. Quick sanity check - do features vary at all between emotions?
print("\n" + "=" * 60)
print("6. SIMPLE NEAREST-CENTROID CLASSIFIER (sanity check)")
print("=" * 60)
from sklearn.neighbors import NearestCentroid
from sklearn.metrics import f1_score, classification_report

train_labels = train_df['emotion'].map(LABEL_MAP).values
test_labels  = test_df['emotion'].map(LABEL_MAP).values

for feat_name, feat_data in [('text', text), ('audio', audio), ('video', video), ('concat', concat)]:
    train_feat = feat_data[:len(train_df)]
    test_feat  = feat_data[len(train_df)+len(dev_df):len(train_df)+len(dev_df)+len(test_df)]
    
    clf = NearestCentroid()
    clf.fit(train_feat, train_labels)
    preds = clf.predict(test_feat)
    wf1 = f1_score(test_labels, preds, average='weighted', zero_division=0)
    print(f"  {feat_name:<8}: W-F1 = {wf1:.4f}")

print("\nFull report for 'text' nearest centroid:")
train_feat = text[:len(train_df)]
test_feat  = text[len(train_df)+len(dev_df):len(train_df)+len(dev_df)+len(test_df)]
clf = NearestCentroid()
clf.fit(train_feat, train_labels)
preds = clf.predict(test_feat)
print(classification_report(test_labels, preds, target_names=LABEL_NAMES, zero_division=0))
