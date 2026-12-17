"""Central path configuration for PT-NL-FQ-Quantizer (env and optional .env overridable)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = os.path.expandvars(val.strip().strip('"').strip("'"))
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(REPO_ROOT / ".env")

LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", str(Path.home() / "Projects" / "llama.cpp")))
LLAMA_BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(LLAMA_CPP_DIR / "build" / "bin")))
QUANT_WORK_ROOT = Path(os.environ.get("QUANT_WORK_ROOT", str(REPO_ROOT / "work")))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(REPO_ROOT / "models")))
HF_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
MLAMA_DIR = Path(os.environ.get("MLAMA_DIR", str(REPO_ROOT / "data" / "mlama")))
FITQ_DIR = REPO_ROOT / "submodules" / "fitq"
PLATOS_KEY_DIR = REPO_ROOT / "submodules" / "platos-key-for-humans"
KLSCORE_BIN = REPO_ROOT / "eval" / "klclean" / "klscore"
TRITON_CACHE_DIR = Path(os.environ.get("TRITON_CACHE_DIR", str(REPO_ROOT / ".triton_cache")))
