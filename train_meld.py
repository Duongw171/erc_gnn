"""
train_meld.py — Huấn luyện MLP / GCN / GAT trên MELD

Chạy:
  python train_meld.py --model MLP
  python train_meld.py --model GCN
  python train_meld.py --model GAT

Ablation study:
  python train_meld.py --model GCN --ablation text_only
  python train_meld.py --model GCN --ablation audio_only
  python train_meld.py --model GCN --ablation video_only
  python train_meld.py --model GCN --ablation no_text
  python train_meld.py --model GCN --ablation no_audio
  python train_meld.py --model GCN --ablation no_video
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

from src.utils        import load_config, set_seed, compute_metrics, save_checkpoint
from src.dataset_meld import parse_meld, build_all_graphs_meld, LABEL_MAP, LABEL_NAMES
from src.models       import build_model_by_name


# ── Ablation helper ─────────────────────────────────────────────────────────

def apply_ablation(text_all, audio_all, video_all, mode: str):
    """
    Zeroing modality không dùng để đánh giá đóng góp từng modality.
    Không sửa array gốc (dùng copy).
    """
    t = text_all.copy()
    a = audio_all.copy()
    v = video_all.copy()

    if mode == 'all':
        pass                        # dùng cả 3, không làm gì
    elif mode == 'text_only':
        a[:] = 0.0; v[:] = 0.0
    elif mode == 'audio_only':
        t[:] = 0.0; v[:] = 0.0
    elif mode == 'video_only':
        t[:] = 0.0; a[:] = 0.0
    elif mode == 'no_text':
        t[:] = 0.0
    elif mode == 'no_audio':
        a[:] = 0.0
    elif mode == 'no_video':
        v[:] = 0.0
    else:
        raise ValueError(f"Unknown ablation mode: {mode}")

    return t, a, v


# ── Epoch runner ─────────────────────────────────────────────────────────────

def run_epoch(model, graphs, optimizer, criterion,
              scaler, device, is_train=True, batch_size=1):
    model.train() if is_train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        if is_train:
            optimizer.zero_grad()

        for i, g in enumerate(graphs):
            x          = g.x.to(device)
            edge_index = g.edge_index.to(device)
            y          = g.y.to(device)

            if is_train:
                if scaler is not None:
                    with torch.amp.autocast('cuda'):
                        logits = model(x, edge_index)
                        loss   = criterion(logits, y) / batch_size
                    scaler.scale(loss).backward()
                    if (i + 1) % batch_size == 0 or (i + 1) == len(graphs):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                else:
                    logits = model(x, edge_index)
                    loss   = criterion(logits, y) / batch_size
                    loss.backward()
                    if (i + 1) % batch_size == 0 or (i + 1) == len(graphs):
                        optimizer.step()
                        optimizer.zero_grad()
            else:
                logits = model(x, edge_index)
                loss   = criterion(logits, y)

            total_loss += loss.item() * (batch_size if is_train else 1)
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    metrics  = compute_metrics(all_labels, all_preds, LABEL_NAMES)
    avg_loss = total_loss / len(graphs)
    return avg_loss, metrics


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',   default='config/config.yaml')
    parser.add_argument('--model',    default='GCN',
                        choices=['MLP', 'GCN', 'GAT'])
    parser.add_argument('--ablation', default='all',
                        choices=['all',
                                 'text_only', 'audio_only', 'video_only',
                                 'no_text',   'no_audio',   'no_video'])
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])

    # MELD có 7 nhãn thay vì 6
    cfg['dataset']['emotions'] = list(LABEL_MAP.keys())

    print(f"{'='*55}")
    print(f"  Model    : {args.model}")
    print(f"  Ablation : {args.ablation}")
    print(f"  Device   : {device}")
    print(f"{'='*55}")

    # ── Load features ────────────────────────────────────────
    feat_dir  = cfg['paths']['features_dir']
    text_all  = np.load(os.path.join(feat_dir, 'text_feat.npy'))
    audio_all = np.load(os.path.join(feat_dir, 'audio_feat.npy'))
    video_all = np.load(os.path.join(feat_dir, 'video_feat.npy'))
    print(f"[Data] text={text_all.shape} "
          f"audio={audio_all.shape} video={video_all.shape}")

    # ── Normalize ────────────────────────────────────────────
    from sklearn.preprocessing import StandardScaler
    for feat in [text_all, audio_all, video_all]:
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        feat /= norms
    scaler_t = StandardScaler().fit(text_all)
    scaler_a = StandardScaler().fit(audio_all)
    scaler_v = StandardScaler().fit(video_all)
    text_all  = scaler_t.transform(text_all)
    audio_all = scaler_a.transform(audio_all)
    video_all = scaler_v.transform(video_all)
    print("[Data] Features normalized (L2 + StandardScaler)")

    # ── Áp dụng ablation ─────────────────────────────────────
    text_all, audio_all, video_all = apply_ablation(
        text_all, audio_all, video_all, args.ablation
    )
    if args.ablation != 'all':
        active = {
            'text_only':  'Text only        (Audio=0, Video=0)',
            'audio_only': 'Audio only       (Text=0,  Video=0)',
            'video_only': 'Video only       (Text=0,  Audio=0)',
            'no_text':    'No text          (Audio+Video only)',
            'no_audio':   'No audio         (Text+Video only)',
            'no_video':   'No video         (Text+Audio only)',
        }
        print(f"[Ablation] {active[args.ablation]}")

    # ── Parse MELD ───────────────────────────────────────────
    train_df, dev_df, test_df = parse_meld(cfg['paths']['meld_root'])
    window  = cfg['graph']['window_size']
    n_train = len(train_df)
    n_dev   = len(dev_df)

    text_train  = text_all[:n_train]
    audio_train = audio_all[:n_train]
    video_train = video_all[:n_train]
    text_dev    = text_all[n_train:n_train+n_dev]
    audio_dev   = audio_all[n_train:n_train+n_dev]
    video_dev   = video_all[n_train:n_train+n_dev]
    text_test   = text_all[n_train+n_dev:]
    audio_test  = audio_all[n_train+n_dev:]
    video_test  = video_all[n_train+n_dev:]

    print(f"[Data] Split: train={n_train} dev={n_dev} test={len(test_df)}")
    print("[Data] Building graphs ...")
    train_graphs = build_all_graphs_meld(
        train_df, text_train, audio_train, video_train, window)
    dev_graphs   = build_all_graphs_meld(
        dev_df,   text_dev,   audio_dev,   video_dev,   window)
    test_graphs  = build_all_graphs_meld(
        test_df,  text_test,  audio_test,  video_test,  window)

    # ── Class weights ────────────────────────────────────────
    labels_np = train_df['emotion'].map(LABEL_MAP).values
    weights   = np.clip(
        compute_class_weight('balanced', classes=np.arange(7), y=labels_np),
        0.1, 6.0
    )
    print(f"[Data] Class weights (capped [0.1, 6.0]):")
    for emo, w in zip(LABEL_NAMES, weights):
        print(f"       {emo:<12}: {w:.3f}")

    weight_tensor = torch.tensor(weights, dtype=torch.float).to(device)
    criterion     = nn.CrossEntropyLoss(weight=weight_tensor,
                                        label_smoothing=0.1)

    # ── Model & optimizer ────────────────────────────────────
    model     = build_model_by_name(args.model, cfg).to(device)
    tcfg      = cfg['training']
    optimizer = AdamW(model.parameters(),
                      lr=tcfg['lr'], weight_decay=tcfg['weight_decay'])
    scheduler = ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5)
    scaler = (torch.amp.GradScaler('cuda')
              if device.type == 'cuda' and tcfg['fp16'] else None)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt_path = (f"checkpoints/best_{args.model.lower()}"
                 f"_{args.ablation}_meld.pt")

    # ── Training loop ────────────────────────────────────────
    best_wf1, patience_cnt = 0.0, 0
    batch_size = tcfg['batch_size']

    for epoch in range(1, tcfg['epochs'] + 1):
        tr_loss, tr_m = run_epoch(model, train_graphs, optimizer,
                                  criterion, scaler, device, True, batch_size)
        vl_loss, vl_m = run_epoch(model, dev_graphs,   optimizer,
                                  criterion, scaler, device, False, batch_size)
        scheduler.step(vl_m['weighted_f1'])

        print(f"Epoch {epoch:03d} | "
              f"Train L={tr_loss:.4f} WF1={tr_m['weighted_f1']:.4f} | "
              f"Dev   L={vl_loss:.4f} WF1={vl_m['weighted_f1']:.4f}")

        if vl_m['weighted_f1'] > best_wf1:
            best_wf1     = vl_m['weighted_f1']
            patience_cnt = 0
            save_checkpoint(model, optimizer, epoch, vl_m, ckpt_path)
        else:
            patience_cnt += 1
            if patience_cnt >= tcfg['patience']:
                print(f"[Train] Early stopping at epoch {epoch}")
                break

    # ── Test ─────────────────────────────────────────────────
    print(f"\n[Test] Load best checkpoint -> {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])

    _, ts_m = run_epoch(model, test_graphs, optimizer,
                        criterion, scaler, device, False, batch_size)

    print(f"\n{'='*55}")
    print(f"  Model      : {args.model}")
    print(f"  Ablation   : {args.ablation}")
    print(f"  Test W-F1  : {ts_m['weighted_f1']:.4f}")
    print(f"  Test Acc   : {ts_m['accuracy']:.4f}")
    print(f"{'='*55}")
    print(f"\n{ts_m['report']}")


if __name__ == '__main__':
    main()