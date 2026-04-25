# ERC-GNN — Nhận diện cảm xúc đa phương thức trong hội thoại

Đồ án tốt nghiệp — ĐH Bách Khoa Hà Nội  
Sinh viên: Nguyễn Văn Dương | GVHD: Nguyễn Minh Tiến

---

## Tổng quan

Xây dựng mô hình GNN (GCN/GAT) nhận diện cảm xúc từ 3 phương thức:
- **Text** → BERT (`bert-base-uncased`)
- **Audio** → Wav2Vec2 (`facebook/wav2vec2-base`)
- **Video** → ResNet-50 (pretrained ImageNet, mean pooling qua frames)

Dataset: **IEMOCAP** (6 nhãn: happy, excited, sad, angry, neutral, frustrated)

---

## Cài đặt

```bash
# 1. Tạo môi trường
conda create -n erc python=3.10
conda activate erc

# 2. PyTorch với CUDA 11.8 (RTX 3050)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu118

# 3. Các thư viện còn lại
pip install -r requirements.txt
```

---

## Cấu trúc thư mục

```
erc_gnn/
├── config/config.yaml          # Toàn bộ hyperparams & đường dẫn
├── data/
│   ├── raw/                    # IEMOCAP giải nén vào đây
│   ├── features/               # .npy sau khi trích xuất
│   └── iemocap_meta.csv
├── src/
│   ├── dataset.py              # Parse + build graph
│   ├── features/               # text.py, audio.py, video.py
│   ├── models/gcn.py           # GCN, GAT
│   └── utils.py
├── scripts/
│   ├── preprocess.py           # IEMOCAP → CSV
│   └── extract_features.py    # CSV → .npy
├── train.py
├── evaluate.py
└── requirements.txt
```

---

## Chạy từng bước

### Bước 1 — Test pipeline (không cần IEMOCAP)

```bash
python train.py --dummy
```

### Bước 2 — Khi có IEMOCAP

```bash
# Parse dữ liệu thô → CSV
python scripts/preprocess.py

# Trích xuất features (chạy 1 lần, lưu .npy)
python scripts/extract_features.py               # cả 3 modality
python scripts/extract_features.py --modality text   # chỉ text
```

### Bước 3 — Huấn luyện

```bash
python train.py
```

### Bước 4 — Đánh giá

```bash
python evaluate.py
```

---

## Thay đổi GCN ↔ GAT

Sửa trong `config/config.yaml`:

```yaml
model:
  type: "GAT"   # hoặc "GCN"
```

---

## Kết quả kỳ vọng (IEMOCAP)

| Mô hình | Weighted F1 |
|---------|-------------|
| GCN baseline | ~55–58% |
| GAT | ~58–62% |
| GAT + tuning | ≥ 62% |
