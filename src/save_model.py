import os
import joblib

from src.logger import logger
from src.config import MODEL_DIR


class ModelSaver:
    """
    Class for saving and loading trained models and related objects.
    """

    def __init__(self):
        os.makedirs(MODEL_DIR, exist_ok=True)

    def save_model(self, model, filename="best_model.pkl"):
        """
        Save trained model.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            joblib.dump(model, filepath)

            logger.info(f"Model saved successfully at {filepath}")

        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise

    def load_model(self, filename="best_model.pkl"):
        """
        Load trained model.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            model = joblib.load(filepath)

            logger.info(f"Model loaded successfully from {filepath}")

            return model

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def save_scaler(self, scaler, filename="scaler.pkl"):
        """
        Save StandardScaler object.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            joblib.dump(scaler, filepath)

            logger.info(f"Scaler saved successfully at {filepath}")

        except Exception as e:
            logger.error(f"Error saving scaler: {e}")
            raise

    def load_scaler(self, filename="scaler.pkl"):
        """
        Load StandardScaler object.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            scaler = joblib.load(filepath)

            logger.info(f"Scaler loaded successfully from {filepath}")

            return scaler

        except Exception as e:
            logger.error(f"Error loading scaler: {e}")
            raise

    def save_features(self, features, filename="selected_features.pkl"):
        """
        Save selected feature names.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            joblib.dump(features, filepath)

            logger.info(f"Selected features saved at {filepath}")

        except Exception as e:
            logger.error(f"Error saving selected features: {e}")
            raise

    def load_features(self, filename="selected_features.pkl"):
        """
        Load selected feature names.
        """
        try:
            filepath = os.path.join(MODEL_DIR, filename)

            features = joblib.load(filepath)

            logger.info(f"Selected features loaded from {filepath}")

            return features

        except Exception as e:
            logger.error(f"Error loading selected features: {e}")
            raise


if __name__ == "__main__":

    saver = ModelSaver()

    print("ModelSaver initialized successfully.")