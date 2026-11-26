#!/usr/bin/env python3
"""Run the repository tools directly, without an editable installation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from adaptivity.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
