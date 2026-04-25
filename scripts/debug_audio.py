"""
scripts/debug_audio.py
Kiểm tra chi tiết lỗi ffmpeg trên các file thất bại

Chạy: python scripts/debug_audio.py
"""

import os
import subprocess

DATA_ROOT = "C:/Users/LOQ/Downloads/erc_gnn/data/MELD"

SPLIT_DIRS = {
    'train': 'train/train_splits',
    'dev':   'dev/dev_splits_complete',
    'test':  'test/output_repeated_splits_test',
}

def check_file(video_path):
    """Chạy ffmpeg và lấy thông báo lỗi đầy đủ."""
    audio_path = video_path.replace('.mp4', '_test.wav')
    cmd = [
        'ffmpeg', '-i', video_path,
        '-ar', '16000', '-ac', '1', '-vn',
        audio_path, '-y'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Xóa file test nếu tạo ra
    if os.path.exists(audio_path):
        os.remove(audio_path)
    return result.returncode, result.stderr


def main():
    fail_files = []

    for split, subdir in SPLIT_DIRS.items():
        video_dir = os.path.join(DATA_ROOT, 'videos', subdir)
        if not os.path.exists(video_dir):
            continue

        for fname in os.listdir(video_dir):
            if not fname.endswith('.mp4'):
                continue
            wav_path = os.path.join(video_dir, fname.replace('.mp4', '.wav'))
            if not os.path.exists(wav_path):
                fail_files.append(os.path.join(video_dir, fname))

    print(f"Tổng file thất bại: {len(fail_files)}")

    # Lấy 5 file đầu để xem lỗi cụ thể
    print("\n=== Kiểm tra 5 file đầu tiên ===")
    for fpath in fail_files[:5]:
        code, stderr = check_file(fpath)
        print(f"\nFile : {os.path.basename(fpath)}")
        print(f"Size : {os.path.getsize(fpath)} bytes")
        print(f"Code : {code}")
        # Lấy dòng lỗi cuối cùng
        err_lines = [l for l in stderr.strip().split('\n') if l.strip()]
        print(f"Error: {err_lines[-1] if err_lines else 'unknown'}")

    # Thống kê kích thước file thất bại
    print("\n=== Thống kê kích thước file thất bại ===")
    sizes = [os.path.getsize(f) for f in fail_files]
    zero  = sum(1 for s in sizes if s == 0)
    small = sum(1 for s in sizes if 0 < s < 1000)
    normal= sum(1 for s in sizes if s >= 1000)
    print(f"  0 bytes (rỗng)  : {zero}")
    print(f"  < 1KB (quá nhỏ) : {small}")
    print(f"  >= 1KB (bình thường): {normal}")

    # Kiểm tra xem .wav đã tạo ra có bị rỗng không
    print("\n=== Kiểm tra .wav đã tạo ===")
    wav_zero = 0
    for split, subdir in SPLIT_DIRS.items():
        video_dir = os.path.join(DATA_ROOT, 'videos', subdir)
        if not os.path.exists(video_dir):
            continue
        for fname in os.listdir(video_dir):
            if fname.endswith('.wav'):
                size = os.path.getsize(
                    os.path.join(video_dir, fname)
                )
                if size == 0:
                    wav_zero += 1
    print(f"  File .wav rỗng (0 bytes): {wav_zero}")


if __name__ == '__main__':
    main()  