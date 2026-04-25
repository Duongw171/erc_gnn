
import os
import sys
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

# Add current dir to path
sys.path.append(os.getcwd())

from src.utils import load_config, set_seed, compute_metrics
from src.dataset_meld import parse_meld, build_all_graphs_meld, LABEL_MAP, LABEL_NAMES
from src.models import build_model_by_name

def eval_checkpoint(ckpt_path):
    cfg = load_config('config/config.yaml')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])
    
    # MELD labels
    cfg['dataset']['emotions'] = list(LABEL_MAP.keys())
    
    # Load features
    feat_dir = cfg['paths']['features_dir']
    text_all = np.load(os.path.join(feat_dir, 'text_feat.npy'))
    audio_all = np.load(os.path.join(feat_dir, 'audio_feat.npy'))
    video_all = np.load(os.path.join(feat_dir, 'video_feat.npy'))
    
    # Normalize (must be consistent with training)
    from sklearn.preprocessing import StandardScaler
    for feat in [text_all, audio_all, video_all]:
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        feat /= norms
    
    # Slicing for test set
    train_df, dev_df, test_df = parse_meld(cfg['paths']['meld_root'])
    n_train = len(train_df)
    n_dev = len(dev_df)
    
    text_test = text_all[n_train + n_dev:]
    audio_test = audio_all[n_train + n_dev:]
    video_test = video_all[n_train + n_dev:]
    
    window = cfg['graph']['window_size']
    test_graphs = build_all_graphs_meld(test_df, text_test, audio_test, video_test, window)
    
    # Determine model type from path
    model_name = 'GCN'
    if 'gat' in ckpt_path.lower(): model_name = 'GAT'
    if 'mlp' in ckpt_path.lower(): model_name = 'MLP'
    
    model = build_model_by_name(model_name, cfg).to(device)
    
    print(f"Loading checkpoint: {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except:
        ckpt = torch.load(ckpt_path, map_location=device)
    
    model.load_state_dict(ckpt['model'])
    model.eval()
    
    all_preds, all_labels = [], []
    with torch.no_grad():
        for g in test_graphs:
            logits = model(g.x.to(device), g.edge_index.to(device))
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_labels.extend(g.y.cpu().tolist())
            
    metrics = compute_metrics(all_labels, all_preds, LABEL_NAMES)
    print(f"\nResults for {ckpt_path}:")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print("\nReport:")
    print(metrics['report'])

if __name__ == "__main__":
    if len(sys.argv) > 1:
        eval_checkpoint(sys.argv[1])
    else:
        # Eval the main one
        eval_checkpoint("checkpoints/best_gcn_meld.pt")
