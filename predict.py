import pandas as pd

from src.config import MODEL_PATH, SCALER_PATH, COLUMN_NAMES
from src.utils import load_object
from src.logger import logger


class HeartDiseasePredictor:
    """
    Heart Disease Prediction Class
    """

    def __init__(self):
        logger.info("Loading trained model...")

        self.model = load_object(MODEL_PATH)

        logger.info("Loading scaler...")

        self.scaler = load_object(SCALER_PATH)

        # Last column is target
        self.feature_names = COLUMN_NAMES[:-1]

        logger.info("Model and Scaler loaded successfully.")

    def predict(self, patient_data):
        """
        Predict Heart Disease

        Parameters
        ----------
        patient_data : list
            List containing 13 input features.

        Returns
        -------
        prediction : int
        probability : float
        """

        try:

            # Convert input to DataFrame
            df = pd.DataFrame(
                [patient_data],
                columns=self.feature_names
            )

            # Scale input
            scaled_data = self.scaler.transform(df)

            # Prediction
            prediction = self.model.predict(scaled_data)[0]

            # Prediction Probability
            probability = None

            if hasattr(self.model, "predict_proba"):
                probability = self.model.predict_proba(scaled_data)[0][1]

            return prediction, probability

        except Exception as e:
            logger.error(f"Prediction Error : {e}")
            raise


if __name__ == "__main__":

    predictor = HeartDiseasePredictor()

    # Sample Patient
    patient = [
        63,     # age
        1,      # sex
        3,      # cp
        145,    # trestbps
        233,    # chol
        1,      # fbs
        0,      # restecg
        150,    # thalach
        0,      # exang
        2.3,    # oldpeak
        0,      # slope
        0,      # ca
        1       # thal
    ]

    prediction, probability = predictor.predict(patient)

    print("\n" + "=" * 50)

    print("Heart Disease Prediction Result")

    print("=" * 50)

    if prediction == 1:
        print("Prediction : Heart Disease Detected")
    else:
        print("Prediction : No Heart Disease")

    if probability is not None:
        print(f"Probability : {probability:.2%}")

    print("=" * 50)