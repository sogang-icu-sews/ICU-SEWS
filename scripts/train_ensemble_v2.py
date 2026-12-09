"""Colab/CLI entry point for the isolated ensemble v2 protocol."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from icu_sews.models.ensemble_v2 import main  # noqa: E402

if __name__ == "__main__":
    main()
