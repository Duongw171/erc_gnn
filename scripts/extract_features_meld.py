"""
scripts/extract_features_meld.py
Trích xuất 3 features cho MELD → lưu .npy

Chạy từng modality:
  python scripts/extract_features_meld.py --modality text
  python scripts/extract_features_meld.py --modality audio
  python scripts/extract_features_meld.py --modality video
  python scripts/extract_features_meld.py --modality all
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np

from src.utils          import load_config, set_seed
from src.features.text  import extract_text_features
from src.features.audio import extract_audio_features
from src.features.video import extract_video_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',   default='config/config.yaml')
    parser.add_argument('--modality', default='all',
                        choices=['all', 'text', 'audio', 'video'])
    args = parser.parse_args()

    cfg      = load_config(args.config)
    set_seed(cfg['training']['seed'])

    feat_dir = cfg['paths']['features_dir']
    meta_csv = cfg['paths']['meta_csv']
    os.makedirs(feat_dir, exist_ok=True)

    print(f"[Extract] Loading {meta_csv} ...")
    df = pd.read_csv(meta_csv)
    print(f"[Extract] {len(df)} utterances")

    if args.modality in ('all', 'text'):
        print("\n[1/3] Text features (BERT) ...")
        extract_text_features(
            texts     = df['text'].fillna('').tolist(),
            cfg       = cfg,
            save_path = os.path.join(feat_dir, 'text_feat.npy'),
        )

    if args.modality in ('all', 'audio'):
        print("\n[2/3] Audio features (Wav2Vec2) ...")
        extract_audio_features(
            audio_paths = df['audio_path'].tolist(),
            cfg         = cfg,
            save_path   = os.path.join(feat_dir, 'audio_feat.npy'),
        )

    if args.modality in ('all', 'video'):
        print("\n[3/3] Video features (ResNet-50) ...")
        extract_video_features(
            video_paths = df['video_path'].tolist(),
            cfg         = cfg,
            save_path   = os.path.join(feat_dir, 'video_feat.npy'),
        )

    # Lưu labels riêng để tiện dùng
    if args.modality == 'all':
        from src.dataset_meld import LABEL_MAP
        labels = df['emotion'].map(LABEL_MAP).values
        np.save(os.path.join(feat_dir, 'labels.npy'), labels)
        print(f"\n[Extract] Saved labels.npy: {labels.shape}")

    print("\n[Extract] Done!")
    print(f"Features saved in: {feat_dir}")


if __name__ == '__main__':
    main()