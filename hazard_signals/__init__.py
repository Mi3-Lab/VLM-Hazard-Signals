"""Active hazard detection with frozen vision-language encoders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"  # embeddings, trained models, and scores (not tracked by Git)
