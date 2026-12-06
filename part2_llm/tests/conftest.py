import sys
from pathlib import Path

# Make ``import kgt`` work without installing the package (src layout).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
