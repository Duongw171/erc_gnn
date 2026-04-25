"""
train.py — Entry point huấn luyện mô hình ERC-GNN

Chạy:
    python train.py
    python train.py --config config/config.yaml
    python train.py --dummy          # test pipeline không cần IEMOCAP
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.utils   import load_config, set_seed, compute_metrics, save_checkpoint
from src.dataset import (build_all_graphs, get_splits,
                         make_dummy_data, LABEL_MAP)
from src.models.models__init__.py  import build_model


def run_epoch(model, graphs, optimizer, criterion,
              scaler, device, is_train=True):
    model.train() if is_train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for g in graphs:
            x          = g.x.to(device)
            edge_index = g.edge_index.to(device)
            y          = g.y.to(device)

            if is_train:
                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    logits = model(x, edge_index)
                    loss   = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x, edge_index)
                loss   = criterion(logits, y)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.cpu().numpy().tolist())

    label_names = list(LABEL_MAP.keys())
    metrics     = compute_metrics(all_labels, all_preds, label_names)
    avg_loss    = total_loss / len(graphs)
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.yaml')
    parser.add_argument('--dummy',  action='store_true',
                        help='Chạy với dummy data để test pipeline')
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])
    print(f"[Train] Device: {device}")

    # ── Load data ─────────────────────────────────────────
    if args.dummy:
        print("[Train] Dùng DUMMY DATA")
        df, text_all, audio_all, video_all = make_dummy_data()
        train_df, val_df, test_df = get_splits(df, cfg)
    else:
        import pandas as pd
        feat_dir  = cfg['paths']['features_dir']
        print(f"[Train] Load features từ {feat_dir}")
        df        = pd.read_csv(cfg['paths']['meta_csv'])
        text_all  = np.load(os.path.join(feat_dir, 'text_feat.npy'))
        audio_all = np.load(os.path.join(feat_dir, 'audio_feat.npy'))
        video_all = np.load(os.path.join(feat_dir, 'video_feat.npy'))
        train_df, val_df, test_df = get_splits(df, cfg)

    window = cfg['graph']['window_size']
    train_graphs = build_all_graphs(train_df, text_all[train_df.index],
                                    audio_all[train_df.index],
                                    video_all[train_df.index], window)
    val_graphs   = build_all_graphs(val_df,   text_all[val_df.index],
                                    audio_all[val_df.index],
                                    video_all[val_df.index],   window)
    test_graphs  = build_all_graphs(test_df,  text_all[test_df.index],
                                    audio_all[test_df.index],
                                    video_all[test_df.index],  window)

    # ── Model, optimizer, loss ────────────────────────────
    model     = build_model(cfg).to(device)
    tcfg      = cfg['training']
    optimizer = AdamW(model.parameters(),
                      lr=tcfg['lr'], weight_decay=tcfg['weight_decay'])
    scheduler = ReduceLROnPlateau(optimizer, mode='max',
                                  factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.cuda.amp.GradScaler(enabled=tcfg['fp16'])

    best_wf1 = 0.0
    patience_cnt = 0
    ckpt_path = cfg['paths']['checkpoint']
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    # ── Training loop ─────────────────────────────────────
    for epoch in range(1, tcfg['epochs'] + 1):
        tr_loss, tr_m = run_epoch(model, train_graphs, optimizer,
                                  criterion, scaler, device, is_train=True)
        vl_loss, vl_m = run_epoch(model, val_graphs, optimizer,
                                  criterion, scaler, device, is_train=False)
        scheduler.step(vl_m['weighted_f1'])

        print(f"Epoch {epoch:03d} | "
              f"Train Loss {tr_loss:.4f} W-F1 {tr_m['weighted_f1']:.4f} | "
              f"Val   Loss {vl_loss:.4f} W-F1 {vl_m['weighted_f1']:.4f}")

        if vl_m['weighted_f1'] > best_wf1:
            best_wf1     = vl_m['weighted_f1']
            patience_cnt = 0
            save_checkpoint(model, optimizer, epoch, vl_m, ckpt_path)
        else:
            patience_cnt += 1
            if patience_cnt >= tcfg['patience']:
                print(f"[Train] Early stopping tại epoch {epoch}")
                break

    print(f"\n[Train] Best Val W-F1: {best_wf1:.4f}")

    # ── Test ──────────────────────────────────────────────
    print("\n[Test] Đánh giá trên tập test...")
    ts_loss, ts_m = run_epoch(model, test_graphs, optimizer,
                               criterion, scaler, device, is_train=False)
    print(f"Test W-F1: {ts_m['weighted_f1']:.4f} | Acc: {ts_m['accuracy']:.4f}")
    print(ts_m['report'])


if __name__ == '__main__':
    main()
