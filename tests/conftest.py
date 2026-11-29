"""Make src/ importable for the tests (the app and scripts do the same)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
