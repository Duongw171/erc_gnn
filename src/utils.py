import yaml
import random
import numpy as np
import torch
from sklearn.metrics import f1_score, classification_report, confusion_matrix


def load_config(path='config/config.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def compute_metrics(y_true, y_pred, label_names=None):
    """
    Trả về dict gồm weighted-F1, accuracy và classification report.
    """
    wf1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    acc = (np.array(y_true) == np.array(y_pred)).mean()
    report = classification_report(
        y_true, y_pred,
        target_names=label_names,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return {'weighted_f1': wf1, 'accuracy': acc, 'report': report, 'cm': cm}


def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({
        'epoch':      epoch,
        'model':      model.state_dict(),
        'optimizer':  optimizer.state_dict(),
        'metrics':    metrics,
    }, path)
    print(f"[Checkpoint] Saved -> {path}  (W-F1: {metrics['weighted_f1']:.4f})")


def load_checkpoint(model, optimizer, path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    print(f"[Checkpoint] Loaded <- {path}  (epoch {ckpt['epoch']})")
    return ckpt['epoch'], ckpt['metrics']
