"""后台下载 Harrier-OSS-v1-27B"""
from huggingface_hub import snapshot_download
import os

token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

print("Downloading microsoft/harrier-oss-v1 (27B)...", flush=True)
path = snapshot_download(
    "microsoft/harrier-oss-v1-27b",
    local_dir="/mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-27b",
    ignore_patterns=["*.pt"],
    token=token,
)
print(f"Done: {path}", flush=True)
