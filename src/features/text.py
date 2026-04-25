import numpy as np
import torch
from tqdm import tqdm
from transformers import BertTokenizer, BertModel


def extract_text_features(texts: list, cfg: dict, save_path: str = None) -> np.ndarray:
    """
    Trích xuất [CLS] embedding từ BERT cho danh sách văn bản.

    Args:
        texts:     list[str] — danh sách transcript của từng utterance
        cfg:       dict config (cfg['features']['text'])
        save_path: nếu truyền vào thì lưu .npy

    Returns:
        np.ndarray shape (N, 768)
    """
    tcfg      = cfg['features']['text']
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained(tcfg['model'])
    model     = BertModel.from_pretrained(tcfg['model']).to(device).eval()

    feats = []
    with torch.no_grad():
        for text in tqdm(texts, desc='[Text] BERT'):
            if not isinstance(text, str) or text.strip() == '':
                text = '[PAD]'
            inputs = tokenizer(
                text,
                return_tensors='pt',
                max_length=tcfg['max_length'],
                truncation=True,
                padding='max_length',
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out    = model(**inputs)
            # [CLS] token → 768-d
            feats.append(out.last_hidden_state[:, 0, :].cpu().numpy())

    feats = np.vstack(feats).astype(np.float32)   # (N, 768)

    if save_path:
        np.save(save_path, feats)
        print(f"[Text] Saved -> {save_path}  shape={feats.shape}")

    return feats
