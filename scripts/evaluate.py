"""Run the evaluation set.

Usage:
    python scripts/evaluate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate import main


if __name__ == "__main__":
    raise SystemExit(main())
