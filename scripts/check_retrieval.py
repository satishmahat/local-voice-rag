"""Print the top 5 knowledge-base chunks for a test query.

Usage:
    python scripts/check_retrieval.py
    python scripts/check_retrieval.py "Who is the CEO of Neutrotex?"
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieve import main


if __name__ == "__main__":
    raise SystemExit(main())
