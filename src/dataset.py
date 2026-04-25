import os
import re
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


EMOTION_MAP = {
    'hap': 'happy',
    'exc': 'excited',
    'sad': 'sad',
    'ang': 'angry',
    'neu': 'neutral',
    'fru': 'frustrated',
}

LABEL_MAP = {
    'happy': 0, 'excited': 1, 'sad': 2,
    'angry': 3, 'neutral': 4, 'frustrated': 5,
}


# ── Parse IEMOCAP ───────────────────────────────────────────────────────────

def parse_iemocap(data_root: str) -> pd.DataFrame:
    """
    Đọc toàn bộ IEMOCAP, trả về DataFrame với các cột:
    utt_id, session, dialog_id, speaker, text, emotion, audio_path, video_path
    """
    records = []

    for session in range(1, 6):
        session_dir = os.path.join(data_root, f'Session{session}')
        emo_dir     = os.path.join(session_dir, 'dialog', 'EmoEvaluation')
        trans_dir   = os.path.join(session_dir, 'dialog', 'transcriptions')

        for emo_file in sorted(os.listdir(emo_dir)):
            if not emo_file.endswith('.txt'):
                continue
            dialog_id = emo_file.replace('.txt', '')

            # Đọc nhãn cảm xúc
            emotions = {}
            with open(os.path.join(emo_dir, emo_file), 'r', encoding='utf-8') as f:
                for line in f:
                    m = re.match(r'\[.+?\]\s+(\S+)\s+(\w+)', line)
                    if m:
                        utt_id, emo = m.group(1), m.group(2)
                        if emo in EMOTION_MAP:
                            emotions[utt_id] = EMOTION_MAP[emo]

            # Đọc transcript
            transcripts = {}
            trans_path = os.path.join(trans_dir, emo_file)
            if os.path.exists(trans_path):
                with open(trans_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        m = re.match(r'(\S+)\s+\[.+?\]:\s+(.+)', line)
                        if m:
                            transcripts[m.group(1)] = m.group(2).strip()

            # Ghép lại
            for utt_id, emotion in emotions.items():
                speaker = 'F' if '_F' in utt_id else 'M'
                audio_path = os.path.join(
                    session_dir, 'sentences', 'wav',
                    dialog_id, f'{utt_id}.wav'
                )
                video_path = os.path.join(
                    session_dir, 'sentences', 'video', 'avi_heads',
                    dialog_id, f'{utt_id}.avi'
                )
                records.append({
                    'utt_id':     utt_id,
                    'session':    session,
                    'dialog_id':  dialog_id,
                    'speaker':    speaker,
                    'text':       transcripts.get(utt_id, ''),
                    'emotion':    emotion,
                    'audio_path': audio_path,
                    'video_path': video_path,
                })

    df = pd.DataFrame(records)
    print(f"Tổng utterances: {len(df)}")
    print(df['emotion'].value_counts())
    return df


def get_splits(df: pd.DataFrame, cfg: dict):
    train_sessions = cfg['dataset']['sessions']['train']
    val_sessions   = cfg['dataset']['sessions']['val']
    test_sessions  = cfg['dataset']['sessions']['test']
    return (
        df[df['session'].isin(train_sessions)].reset_index(drop=True),
        df[df['session'].isin(val_sessions)].reset_index(drop=True),
        df[df['session'].isin(test_sessions)].reset_index(drop=True),
    )


# ── Build Conversation Graph ────────────────────────────────────────────────

def build_graph(dialog_df: pd.DataFrame,
                text_feats: np.ndarray,
                audio_feats: np.ndarray,
                video_feats: np.ndarray,
                window_size: int = 10) -> Data:
    """
    Xây đồ thị cho 1 dialog.
    Nodes  = utterances
    Edges  = temporal (cửa sổ window_size) + speaker (cùng người nói)
    """
    N        = len(dialog_df)
    speakers = dialog_df['speaker'].tolist()
    labels   = [LABEL_MAP[e] for e in dialog_df['emotion']]

    # Node features: concat 3 modality
    x = np.concatenate([text_feats, audio_feats, video_feats], axis=1)
    x = torch.tensor(x, dtype=torch.float)

    src, dst = [], []
    for i in range(N):
        for j in range(max(0, i - window_size), i):
            # Temporal edges (bidirectional)
            src += [j, i]
            dst += [i, j]
            # Extra speaker edges nếu cùng người nói
            if speakers[i] == speakers[j]:
                src += [j, i]
                dst += [i, j]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    y          = torch.tensor(labels, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y,
                num_nodes=N, dialog_id=dialog_df['dialog_id'].iloc[0])


def build_all_graphs(df: pd.DataFrame,
                     text_all: np.ndarray,
                     audio_all: np.ndarray,
                     video_all: np.ndarray,
                     window_size: int = 10):
    graphs = []
    for _, group in df.groupby('dialog_id', sort=False):
        idx = group.index.tolist()
        g = build_graph(
            group.reset_index(drop=True),
            text_all[idx],
            audio_all[idx],
            video_all[idx],
            window_size=window_size,
        )
        graphs.append(g)
    print(f"Tổng dialogs: {len(graphs)}")
    return graphs


# ── Dummy data (test pipeline không cần IEMOCAP) ────────────────────────────

def make_dummy_data(n_dialogs=5, n_utt=15):
    import random
    emotions = list(LABEL_MAP.keys())
    records  = []
    for d in range(n_dialogs):
        for u in range(n_utt):
            records.append({
                'utt_id':     f'Ses0{d+1}_d{d}_utt{u}',
                'session':    (d % 5) + 1,
                'dialog_id':  f'dialog_{d:02d}',
                'speaker':    'F' if u % 2 == 0 else 'M',
                'text':       f'dummy utterance {u}',
                'emotion':    random.choice(emotions),
                'audio_path': '',
                'video_path': '',
            })
    df          = pd.DataFrame(records)
    text_feats  = np.random.randn(len(df), 768).astype(np.float32)
    audio_feats = np.random.randn(len(df), 768).astype(np.float32)
    video_feats = np.random.randn(len(df), 2048).astype(np.float32)
    return df, text_feats, audio_feats, video_feats
