"""
scripts/extract_audio.py
Tách audio .wav từ video .mp4 của MELD
- Bỏ qua file ._* (macOS metadata)
- Bỏ qua file < 1KB (không phải video thật)

Chạy: python scripts/extract_audio.py
"""

import os
import subprocess
from tqdm import tqdm

DATA_ROOT = "C:/Users/LOQ/Downloads/erc_gnn/data/MELD"

SPLIT_DIRS = {
    'train': 'train/train_splits',
    'dev':   'dev/dev_splits_complete',
    'test':  'test/output_repeated_splits_test',
}


def is_valid_video(fpath: str) -> bool:
    """Bỏ qua file metadata macOS và file quá nhỏ."""
    fname = os.path.basename(fpath)
    if fname.startswith('._'):        # macOS metadata
        return False
    if os.path.getsize(fpath) < 1000: # < 1KB không phải video
        return False
    return True


def extract_audio(video_path: str, audio_path: str) -> bool:
    if os.path.exists(audio_path):
        return True
    cmd = [
        'ffmpeg', '-i', video_path,
        '-ar', '16000', '-ac', '1', '-vn',
        audio_path, '-y', '-loglevel', 'error'
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def main():
    total_ok   = 0
    total_skip = 0
    total_fail = 0
    corrupt    = []

    for split, subdir in SPLIT_DIRS.items():
        video_dir = os.path.join(DATA_ROOT, 'videos', subdir)
        if not os.path.exists(video_dir):
            print(f"[Skip] Không tìm thấy: {video_dir}")
            continue

        # Chỉ lấy file hợp lệ
        mp4_files = [
            f for f in os.listdir(video_dir)
            if f.endswith('.mp4') and is_valid_video(
                os.path.join(video_dir, f)
            )
        ]
        print(f"\n[{split}] {len(mp4_files)} file hợp lệ")

        ok = skip = fail = 0
        for fname in tqdm(mp4_files, desc=f"[{split}]"):
            video_path = os.path.join(video_dir, fname)
            audio_path = os.path.join(
                video_dir, fname.replace('.mp4', '.wav')
            )
            if os.path.exists(audio_path):
                skip += 1
                continue
            if extract_audio(video_path, audio_path):
                ok += 1
            else:
                fail += 1
                corrupt.append(fname)

        print(f"  OK: {ok} | Skip (đã có): {skip} | Fail: {fail}")
        total_ok   += ok
        total_skip += skip
        total_fail += fail

    print(f"\n{'='*40}")
    print(f"Tách thành công  : {total_ok}")
    print(f"Đã có sẵn (skip) : {total_skip}")
    print(f"Thất bại (corrupt): {total_fail}")
    if corrupt:
        print(f"\nFile corrupt ({len(corrupt)}):")
        for f in corrupt:
            print(f"  {f}")
    print("\nDone!")


if __name__ == '__main__':
    main()