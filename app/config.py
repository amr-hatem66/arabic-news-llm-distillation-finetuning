import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Keep Transformers strictly on PyTorch (avoids slow/conflicting TensorFlow imports)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
LOCAL_ADAPTER_DIR = BASE_DIR / "new-finetune-amrr-last"
LOCUST_REPORT_PATH = BASE_DIR / "locust_results.html"

# Model configuration (override via environment variables or .env)
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
HF_ADAPTER_ID = os.getenv(
    "HF_ADAPTER_ID",
    "AmrHatem22/arabic-news-extract-translate-lora",
)
# "hf" loads from Hugging Face Hub (falls back to local if offline); "local" loads local folder first
ADAPTER_SOURCE = os.getenv("ADAPTER_SOURCE", "hf").lower()
HF_TOKEN = os.getenv("HF_TOKEN") or None

# Inference settings
USE_4BIT = os.getenv("USE_4BIT", "true").lower() in ("1", "true", "yes")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "1024"))
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
