#!/usr/bin/env python3
"""
Download chinese-roberta-wwm-ext from HuggingFace mirror.
Model will be saved to ./chinese_roberta_wwm_ext/

Uses hf-mirror.com for users in mainland China.
If this fails, try with a VPN or download manually from:
https://hf-mirror.com/hfl/chinese-roberta-wwm-ext

The model is ~400MB. Download time depends on your network speed.
"""

import os
import sys
import time

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chinese_roberta_wwm_ext')
os.makedirs(SAVE_DIR, exist_ok=True)

MIRROR_URL = 'https://hf-mirror.com/hfl/chinese-roberta-wwm-ext/resolve/main'
FILES = [
    'config.json',
    'pytorch_model.bin',  # ~400 MB
    'vocab.txt',
]

def download_file(url, save_path):
    """Download with resume support and progress display."""
    import requests

    tmp_path = save_path + '.part'
    resume_pos = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
    headers = {'Range': f'bytes={resume_pos}-'} if resume_pos > 0 else {}

    print(f'  Connecting...', end='', flush=True)
    r = requests.get(url, headers=headers, stream=True, timeout=60)
    content_length = int(r.headers.get('content-length', 0))
    total_size = resume_pos + content_length
    downloaded = resume_pos

    mode = 'ab' if resume_pos > 0 else 'wb'
    start_time = time.time()
    with open(tmp_path, mode) as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                f.flush()
                downloaded += len(chunk)
                elapsed = max(time.time() - start_time, 0.1)
                speed = (downloaded - resume_pos) / elapsed / 1024 / 1024
                pct = downloaded / total_size * 100 if total_size > 0 else 0
                sys.stdout.write(
                    f'\r  {downloaded / 1024 / 1024:.0f} / {total_size / 1024 / 1024:.0f} MB '
                    f'({pct:.0f}%)  {speed:.1f} MB/s    '
                )
                sys.stdout.flush()

    os.rename(tmp_path, save_path)
    print(f'\r  Done! {downloaded / 1024 / 1024:.0f} MB')

def main():
    for fname in FILES:
        fpath = os.path.join(SAVE_DIR, fname)
        if os.path.exists(fpath):
            print(f'{fname} already exists ({os.path.getsize(fpath) / 1024 / 1024:.0f} MB)')
            continue

        url = f'{MIRROR_URL}/{fname}'
        print(f'Downloading {fname}...')
        try:
            download_file(url, fpath)
        except Exception as e:
            print(f'\n  ERROR: {e}')
            print(f'  Manual download: {url}')
            print(f'  Save to: {fpath}')
            return 1

    print(f'\nAll files downloaded to: {SAVE_DIR}')
    print('Files:', os.listdir(SAVE_DIR))
    return 0

if __name__ == '__main__':
    sys.exit(main())
