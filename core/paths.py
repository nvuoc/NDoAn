from pathlib import Path

CORE = Path(__file__).resolve().parent
ROOT = CORE.parent
STATIC = CORE / "static"
DATA = ROOT / "data"
