import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

LABEL_MAP = {
    'neutral': 0, 'surprise': 1, 'fear':    2,
    'sadness': 3, 'joy':      4, 'disgust': 5, 'anger': 6
}
LABEL_NAMES = list(LABEL_MAP.keys())

SPLIT_VIDEO_DIR = {
    'train': 'train/train_splits',
    'dev':   'dev/dev_splits_complete',
    'test':  'test/output_repeated_splits_test',
}


def parse_meld(data_root: str):
    splits = {}

    for split in ['train', 'dev', 'test']:
        csv_path = os.path.join(data_root, 'raw', f'{split}_sent_emo.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"File not found: {csv_path}")

        df = pd.read_csv(csv_path)

        # Chuẩn hóa tên cột
        df = df.rename(columns={
            'Utterance':    'text',
            'Emotion':      'emotion',
            'Speaker':      'speaker',
            'Dialogue_ID':  'dialog_id',
            'Utterance_ID': 'utt_id',
        })
        df['emotion'] = df['emotion'].str.lower()

        # Chỉ giữ 7 nhãn hợp lệ
        df = df[df['emotion'].isin(LABEL_MAP)].reset_index(drop=True)

        # Tạo video_path TRƯỚC khi lọc
        video_subdir = SPLIT_VIDEO_DIR[split]
        df['video_path'] = df.apply(
            lambda r: os.path.join(
                data_root, 'videos', video_subdir,
                f"dia{r['dialog_id']}_utt{r['utt_id']}.mp4"
            ), axis=1
        )
        df['audio_path'] = df['video_path'].str.replace(
            '.mp4', '.wav', regex=False
        )
        df['split'] = split

        # Lọc bỏ utterance không có file video (SAU khi tạo cột)
        before = len(df)
        df = df[df['video_path'].apply(os.path.exists)].reset_index(drop=True)
        after = len(df)
        if before != after:
            print(f"[MELD] {split}: dropped {before - after} utterances missing video")

        splits[split] = df

    for name, df in splits.items():
        print(f"[MELD] {name:5s}: {len(df):5d} utterances | "
              f"{df['dialog_id'].nunique():3d} dialogs")

    return splits['train'], splits['dev'], splits['test']


def build_graph_meld(dialog_df, text_feats, audio_feats,
                     video_feats, window_size=10):
    N        = len(dialog_df)
    speakers = dialog_df['speaker'].tolist()
    labels   = [LABEL_MAP[e] for e in dialog_df['emotion']]

    x = np.concatenate([text_feats, audio_feats, video_feats], axis=1)
    x = torch.tensor(x, dtype=torch.float)

    src, dst = [], []
    for i in range(N):
        for j in range(max(0, i - window_size), i):
            src += [j, i]
            dst += [i, j]
            if speakers[i] == speakers[j]:
                src += [j, i]
                dst += [i, j]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    y          = torch.tensor(labels, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y, num_nodes=N)


def build_all_graphs_meld(df, text_all, audio_all,
                          video_all, window_size=10):
    graphs = []
    for _, group in df.groupby('dialog_id', sort=True):
        idx = group.index.tolist()
        g   = build_graph_meld(
            group.reset_index(drop=True),
            text_all[idx], audio_all[idx], video_all[idx],
            window_size=window_size,
        )
        graphs.append(g)
    print(f"[MELD] Total graphs: {len(graphs)}")
    return graphs