from pathlib import Path
from xml.parsers.expat import model

# Project root: the directory containing pyproject.toml
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Main directories
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Figure and insights directories
figures_dir_raw_data=PROJECT_ROOT / "reports" / "figures_raw_data"
figures_dir_ml_data=PROJECT_ROOT / "reports" / "figures_ml_data"
insights_dir=PROJECT_ROOT / "reports" / "insights"
# Dataset
RAW_DATA_PATH = DATA_DIR / "raw"
ML_DATA_PATH = DATA_DIR / "ml_dataset"
