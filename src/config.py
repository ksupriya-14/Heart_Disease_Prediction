import os

# ==============================
# Project Directories
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

# ==============================
# Dataset Path
# ==============================

DATA_PATH = os.path.join(RAW_DATA_DIR, "processed.cleveland.data")

# ==============================
# Model Save Paths
# ==============================

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ==============================
# Dataset Columns
# ==============================

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]

# ==============================
# Target Column
# ==============================

TARGET_COLUMN = "target"

# ==============================
# Random Seed
# ==============================

RANDOM_STATE = 42

# ==============================
# Train Test Split
# ==============================

TEST_SIZE = 0.2

# ==============================
# Cross Validation
# ==============================

CV = 5

# ==============================
# Output Directories
# ==============================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)