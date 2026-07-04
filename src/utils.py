import os
import json
import joblib
import pandas as pd

from src.logger import logger


# ==========================================
# Create Directory
# ==========================================

def create_directory(path):
    """
    Create a directory if it does not exist.
    """
    try:
        os.makedirs(path, exist_ok=True)
        logger.info(f"Directory created: {path}")
    except Exception as e:
        logger.error(f"Error creating directory: {e}")
        raise


# ==========================================
# Save DataFrame
# ==========================================

def save_csv(df, file_path):
    """
    Save DataFrame to CSV.
    """
    try:
        df.to_csv(file_path, index=False)
        logger.info(f"CSV saved at {file_path}")
    except Exception as e:
        logger.error(f"Error saving CSV: {e}")
        raise


# ==========================================
# Load DataFrame
# ==========================================

def load_csv(file_path):
    """
    Load CSV file.
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"CSV loaded from {file_path}")
        return df
    except Exception as e:
        logger.error(f"Error loading CSV: {e}")
        raise


# ==========================================
# Save Model
# ==========================================

def save_object(obj, file_path):
    """
    Save any Python object using joblib.
    """
    try:
        joblib.dump(obj, file_path)
        logger.info(f"Object saved at {file_path}")
    except Exception as e:
        logger.error(f"Error saving object: {e}")
        raise


# ==========================================
# Load Model
# ==========================================

def load_object(file_path):
    """
    Load saved Python object.
    """
    try:
        obj = joblib.load(file_path)
        logger.info(f"Object loaded from {file_path}")
        return obj
    except Exception as e:
        logger.error(f"Error loading object: {e}")
        raise


# ==========================================
# Save Metrics
# ==========================================

def save_metrics(metrics, file_path):
    """
    Save evaluation metrics as JSON.
    """
    try:
        with open(file_path, "w") as file:
            json.dump(metrics, file, indent=4)

        logger.info(f"Metrics saved at {file_path}")

    except Exception as e:
        logger.error(f"Error saving metrics: {e}")
        raise


# ==========================================
# Load Metrics
# ==========================================

def load_metrics(file_path):
    """
    Load metrics JSON file.
    """
    try:
        with open(file_path, "r") as file:
            metrics = json.load(file)

        logger.info(f"Metrics loaded from {file_path}")
        return metrics

    except Exception as e:
        logger.error(f"Error loading metrics: {e}")
        raise