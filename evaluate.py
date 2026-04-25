"""
evaluate.py — Đánh giá mô hình đã train trên tập test

Chạy:
    python evaluate.py
    python evaluate.py --config config/config.yaml --checkpoint checkpoints/best_model.pt
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils   import load_config, set_seed, compute_metrics, load_checkpoint
from src.dataset import build_all_graphs, get_splits, LABEL_MAP
from src.models.models__init__.py  import build_model


def plot_confusion_matrix(cm, label_names, save_path='confusion_matrix.png'):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[Evaluate] Confusion matrix saved → {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     default='config/config.yaml')
    parser.add_argument('--checkpoint', default=None)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])

    import pandas as pd
    feat_dir  = cfg['paths']['features_dir']
    df        = pd.read_csv(cfg['paths']['meta_csv'])
    text_all  = np.load(os.path.join(feat_dir, 'text_feat.npy'))
    audio_all = np.load(os.path.join(feat_dir, 'audio_feat.npy'))
    video_all = np.load(os.path.join(feat_dir, 'video_feat.npy'))

    _, _, test_df = get_splits(df, cfg)
    window = cfg['graph']['window_size']
    test_graphs = build_all_graphs(
        test_df,
        text_all[test_df.index],
        audio_all[test_df.index],
        video_all[test_df.index],
        window,
    )

    model     = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    ckpt_path = args.checkpoint or cfg['paths']['checkpoint']
    load_checkpoint(model, optimizer, ckpt_path, device)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for g in test_graphs:
            logits = model(g.x.to(device), g.edge_index.to(device))
            preds  = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(g.y.numpy().tolist())

    label_names = list(LABEL_MAP.keys())
    metrics     = compute_metrics(all_labels, all_preds, label_names)

    print(f"\nWeighted F1 : {metrics['weighted_f1']:.4f}")
    print(f"Accuracy    : {metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(metrics['report'])

    plot_confusion_matrix(metrics['cm'], label_names)


if __name__ == '__main__':
    main()
