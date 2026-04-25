import numpy as np
import torch
import cv2
from PIL import Image
from tqdm import tqdm
from torchvision import models, transforms


def _build_backbone(model_name: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_name == 'resnet50':
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    elif model_name == 'resnet18':
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif model_name == 'efficientnet_b0':
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        backbone.classifier = torch.nn.Identity()
        return backbone.to(device).eval()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Bỏ lớp fc cuối (classification head)
    backbone = torch.nn.Sequential(*list(backbone.children())[:-1])
    return backbone.to(device).eval()


_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def _sample_frames(video_path: str, n_frames: int):
    """Sample đều n_frames từ video, trả về list PIL Images."""
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
    cap.release()
    return frames


def extract_video_features(video_paths: list, cfg: dict, save_path: str = None) -> np.ndarray:
    """
    Trích xuất CNN embedding cho danh sách file video .avi/.mp4.

    Pipeline mỗi utterance:
      1. Sample n_frames đều từ video
      2. Đưa qua ResNet-50 pretrained (bỏ fc cuối)
      3. Average pooling qua frames → 1 vector 2048-d

    Args:
        video_paths: list[str]
        cfg:         dict config (cfg['features']['video'])
        save_path:   nếu truyền vào thì lưu .npy

    Returns:
        np.ndarray shape (N, 2048)
    """
    vcfg     = cfg['features']['video']
    backbone = _build_backbone(vcfg['model'])
    n_frames = vcfg['n_frames']
    out_dim  = vcfg['dim']

    feats = []
    with torch.no_grad():
        for path in tqdm(video_paths, desc='[Video] CNN'):
            try:
                frames = _sample_frames(path, n_frames)
                if not frames:
                    raise ValueError("No frames extracted")

                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                batch = torch.stack([_preprocess(f) for f in frames]).to(device)
                out   = backbone(batch)                    # (n_frames, dim, 1, 1)
                out   = out.squeeze(-1).squeeze(-1)        # (n_frames, dim)
                feat  = out.mean(dim=0).cpu().numpy()      # (dim,)
            except Exception as e:
                print(f"[Video] Error {path}: {e}")
                feat = np.zeros(out_dim, dtype=np.float32)
            feats.append(feat)

    feats = np.vstack(feats).astype(np.float32)   # (N, 2048)

    if save_path:
        np.save(save_path, feats)
        print(f"[Video] Saved -> {save_path}  shape={feats.shape}")

    return feats
