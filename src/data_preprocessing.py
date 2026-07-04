import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
    SCALER_PATH
)

from src.logger import logger
from src.utils import save_object


class DataPreprocessor:
    """
    Preprocess the Heart Disease dataset.
    """

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def preprocess(self):
        """
        Complete preprocessing pipeline.

        Returns:
            X_train_scaled
            X_test_scaled
            y_train
            y_test
        """

        logger.info("=" * 60)
        logger.info("Starting Data Preprocessing")
        logger.info("=" * 60)

        # ------------------------------------
        # Dataset Information
        # ------------------------------------
        logger.info(f"Dataset Shape : {self.df.shape}")

        # ------------------------------------
        # Remove Duplicates
        # ------------------------------------
        duplicate_rows = self.df.duplicated().sum()

        if duplicate_rows > 0:
            self.df.drop_duplicates(inplace=True)
            logger.info(f"Removed {duplicate_rows} duplicate rows.")
        else:
            logger.info("No duplicate rows found.")

        # ------------------------------------
        # Missing Values
        # ------------------------------------
        logger.info("Checking missing values...")

        missing_values = self.df.isnull().sum()

        logger.info("\n%s", missing_values)

        if missing_values.sum() > 0:

            logger.info("Handling missing values using Median...")

            imputer = SimpleImputer(strategy="median")

            self.df[:] = imputer.fit_transform(self.df)

            logger.info("Missing values handled successfully.")

        else:

            logger.info("No missing values found.")

        # ------------------------------------
        # Convert Target Variable
        # ------------------------------------
        logger.info("Converting target into binary class...")

        # 0 -> No Disease
        # 1,2,3,4 -> Disease

        self.df[TARGET_COLUMN] = self.df[TARGET_COLUMN].apply(
            lambda x: 0 if x == 0 else 1
        )

        logger.info("Target conversion completed.")

        # ------------------------------------
        # Feature / Target Split
        # ------------------------------------
        X = self.df.drop(columns=[TARGET_COLUMN])

        y = self.df[TARGET_COLUMN]

        logger.info(f"Features Shape : {X.shape}")
        logger.info(f"Target Shape   : {y.shape}")

        # ------------------------------------
        # Train Test Split
        # ------------------------------------
        logger.info("Splitting dataset...")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        logger.info(f"Training Samples : {X_train.shape[0]}")
        logger.info(f"Testing Samples  : {X_test.shape[0]}")

        # ------------------------------------
        # Feature Scaling
        # ------------------------------------
        logger.info("Scaling features...")

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        logger.info("Feature scaling completed.")

        # ------------------------------------
        # Save Scaler
        # ------------------------------------
        save_object(scaler, SCALER_PATH)

        logger.info(f"Scaler saved at {SCALER_PATH}")

        logger.info("=" * 60)
        logger.info("Data Preprocessing Completed Successfully")
        logger.info("=" * 60)

        return (
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test
        )


if __name__ == "__main__":

    from src.data_loader import DataLoader

    loader = DataLoader()

    df = loader.load_data()

    processor = DataPreprocessor(df)

    X_train, X_test, y_train, y_test = processor.preprocess()

    print("\n===== Dataset Information =====")
    print("Training Features :", X_train.shape)
    print("Testing Features  :", X_test.shape)
    print("Training Labels   :", y_train.shape)
    print("Testing Labels    :", y_test.shape)

    print("\n===== Missing Values After Preprocessing =====")
    print(processor.df.isnull().sum())

    print("\n===== Target Distribution =====")
    print(processor.df[TARGET_COLUMN].value_counts())