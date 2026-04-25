"""
scripts/preprocess.py
─────────────────────
Parse IEMOCAP raw data → iemocap_meta.csv

Chạy:
    python scripts/preprocess.py
    python scripts/preprocess.py --config config/config.yaml
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils   import load_config
from src.dataset import parse_iemocap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()

    cfg       = load_config(args.config)
    data_root = cfg['paths']['data_root']
    out_csv   = cfg['paths']['meta_csv']

    print(f"[Preprocess] data_root = {data_root}")
    df = parse_iemocap(data_root)

    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    df.to_csv(out_csv, index=False, encoding='utf-8')
    print(f"[Preprocess] Saved → {out_csv}  ({len(df)} utterances)")


if __name__ == '__main__':
    main()
