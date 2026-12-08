import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(os.environ.get("TGSEARCH_HOME", Path(__file__).resolve().parent.parent))
DB_PATH = ROOT / "data" / "tgsearch.db"
LOG_DIR = ROOT / "data" / "logs"
LLAMA_DIR = ROOT / ".runtime" / "llama"
EMBED_MODEL = ROOT / "models" / "bge-m3-q8_0.gguf"
RERANK_MODEL = ROOT / "models" / "bge-reranker-v2-m3-q8_0.gguf"
EMBED_DIM = 1024

# "cpu" keeps the models off the GPU; any other value is a llama.cpp device name.
DEVICE = os.environ.get("TGSEARCH_DEVICE", "Vulkan0")
LINK_BASE = "https://t.me/teslam3y/"
TZ = ZoneInfo("Europe/Kyiv")
