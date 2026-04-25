"""
scripts/extract_features.py
────────────────────────────
Trích xuất features offline từ IEMOCAP → lưu .npy

Chạy toàn bộ:
    python scripts/extract_features.py

Chỉ 1 modality:
    python scripts/extract_features.py --modality text
    python scripts/extract_features.py --modality audio
    python scripts/extract_features.py --modality video
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd

from src.utils             import load_config, set_seed
from src.features.text     import extract_text_features
from src.features.audio    import extract_audio_features
from src.features.video    import extract_video_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',   default='config/config.yaml')
    parser.add_argument('--modality', default='all',
                        choices=['all', 'text', 'audio', 'video'])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg['training']['seed'])

    meta_csv  = cfg['paths']['meta_csv']
    feat_dir  = cfg['paths']['features_dir']
    os.makedirs(feat_dir, exist_ok=True)

    print(f"[Extract] Loading metadata from {meta_csv}")
    df = pd.read_csv(meta_csv)

    if args.modality in ('all', 'text'):
        extract_text_features(
            texts     = df['text'].tolist(),
            cfg       = cfg,
            save_path = os.path.join(feat_dir, 'text_feat.npy'),
        )

    if args.modality in ('all', 'audio'):
        extract_audio_features(
            audio_paths = df['audio_path'].tolist(),
            cfg         = cfg,
            save_path   = os.path.join(feat_dir, 'audio_feat.npy'),
        )

    if args.modality in ('all', 'video'):
        extract_video_features(
            video_paths = df['video_path'].tolist(),
            cfg         = cfg,
            save_path   = os.path.join(feat_dir, 'video_feat.npy'),
        )

    print("[Extract] Done!")


if __name__ == '__main__':
    main()
