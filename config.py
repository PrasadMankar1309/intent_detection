from pathlib import Path

BASE_DIR   = Path(__file__).parent
MODEL_PATH = str(BASE_DIR / "models" / "all-MiniLM-L6-v2")
DATA_DIR   = BASE_DIR / "data"
INDEX_PATH = DATA_DIR / "faiss_index.bin"
META_PATH  = DATA_DIR / "intent_meta.json"

EMBEDDING_DEVICE    = "cpu"
EMBEDDING_NORMALIZE = True
BATCH_SIZE          = 64

SIMILARITY_THRESHOLD = 0.70
TOP_K                = 3
USE_FAISS            = True

LOG_LEVEL  = "INFO"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
