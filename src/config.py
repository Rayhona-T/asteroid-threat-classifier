from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_PATH = ARTIFACTS_DIR / "asteroid_classifier.joblib"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH = ARTIFACTS_DIR / "evaluation_results.json"
DATASET_PATH = DATA_DIR / "asteroids.csv"
