"""Shared paths, target names, and reproducibility defaults for the project."""

from pathlib import Path

# Kept relative to config.py so the project runs cleanly from any working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# Workspace and artifact directories
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
SCREENSHOTS_DIR: Path = OUTPUTS_DIR / "screenshots"
REPORT_DIR: Path = PROJECT_ROOT / "report"

# Dataset file paths
RAW_DATA_FILE: Path = RAW_DATA_DIR / "sales_deals_revenue.csv"
# Expected SHA-256 of the untouched raw export; preprocessing checks against this.
RAW_DATA_SHA256: str = (
    "033C857377BD04A6DD2C8DD538AC44F12466CEFB12BFAE4CEB14CC131ECB97D6"
)
CLEANED_DATA_FILE: Path = PROCESSED_DATA_DIR / "sales_deals_cleaned.csv"
DATA_QUALITY_REPORT_FILE: Path = METRICS_DIR / "data_quality_summary.json"
AMBIGUOUS_DATES_AUDIT_FILE: Path = METRICS_DIR / "ambiguous_dates_audit.csv"

# Target columns
CLASSIFICATION_TARGET: str = "deal_won"
REGRESSION_TARGET: str = "final_deal_revenue"

# Fixed seed and split ratio so all experiments share the same train/test partitions.
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2


def ensure_directories() -> None:
    """Create standard project directories if they do not already exist."""
    directories = (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        NOTEBOOKS_DIR,
        MODELS_DIR,
        GRAPHS_DIR,
        METRICS_DIR,
        SCREENSHOTS_DIR,
        REPORT_DIR,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
