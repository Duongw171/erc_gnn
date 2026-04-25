import numpy as np
import torch
import librosa
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model


def extract_audio_features(audio_paths: list, cfg: dict, save_path: str = None) -> np.ndarray:
    """
    Trích xuất mean-pooled embedding từ Wav2Vec2 cho danh sách file .wav.

    Args:
        audio_paths: list[str] — đường dẫn tới file .wav của từng utterance
        cfg:         dict config (cfg['features']['audio'])
        save_path:   nếu truyền vào thì lưu .npy

    Returns:
        np.ndarray shape (N, 768)
    """
    acfg      = cfg['features']['audio']
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = Wav2Vec2Processor.from_pretrained(acfg['model'])
    model     = Wav2Vec2Model.from_pretrained(acfg['model']).to(device).eval()

    max_samples = acfg['sample_rate'] * acfg['max_sec']
    feats = []

    with torch.no_grad():
        for path in tqdm(audio_paths, desc='[Audio] Wav2Vec2'):
            try:
                speech, _ = librosa.load(path, sr=acfg['sample_rate'])
                speech     = speech[:max_samples]
                inputs     = processor(
                    speech,
                    sampling_rate=acfg['sample_rate'],
                    return_tensors='pt',
                    padding=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                out    = model(**inputs)
                # Mean pooling theo time dimension → 768-d
                feat = out.last_hidden_state.mean(dim=1).cpu().numpy()
            except Exception as e:
                print(f"[Audio] Error {path}: {e}")
                feat = np.zeros((1, acfg['dim']), dtype=np.float32)
            feats.append(feat)

    feats = np.vstack(feats).astype(np.float32)   # (N, 768)

    if save_path:
        np.save(save_path, feats)
        print(f"[Audio] Saved -> {save_path}  shape={feats.shape}")

    return feats
