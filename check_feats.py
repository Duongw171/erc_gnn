
import numpy as np
import os

feat_dir = "C:/Users/LOQ/Downloads/erc_gnn/data/features/meld"
for f in ['text_feat.npy', 'audio_feat.npy', 'video_feat.npy']:
    path = os.path.join(feat_dir, f)
    data = np.load(path)
    print(f"\nFeature: {f}")
    print(f"  Shape: {data.shape}")
    print(f"  Mean:  {np.mean(data):.4f}")
    print(f"  Std:   {np.std(data):.4f}")
    print(f"  Min:   {np.min(data):.4f}")
    print(f"  Max:   {np.max(data):.4f}")
    print(f"  Zeros: {np.sum(data == 0)} / {data.size}")
