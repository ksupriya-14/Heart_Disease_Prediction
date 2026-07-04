import pandas as pd

from src.config import DATA_PATH, COLUMN_NAMES
from src.logger import logger


class DataLoader:
    """
    Class for loading the Heart Disease dataset.
    """

    def __init__(self, file_path=DATA_PATH):
        self.file_path = file_path

    def load_data(self):
        """
        Load the dataset and return a cleaned DataFrame.
        """

        try:
            logger.info("Loading dataset...")

            # Load dataset
            df = pd.read_csv(
                self.file_path,
                header=None,
                names=COLUMN_NAMES,
                na_values="?"
            )

            logger.info(f"Dataset loaded successfully.")
            logger.info(f"Shape: {df.shape}")

            # Convert numeric columns
            df = df.apply(pd.to_numeric)

            logger.info("Converted all columns to numeric.")

            return df

        except FileNotFoundError:
            logger.error(f"Dataset not found at: {self.file_path}")
            raise

        except Exception as e:
            logger.error(f"Error while loading dataset: {e}")
            raise


if __name__ == "__main__":

    loader = DataLoader()

    df = loader.load_data()

    print(df.head())
    print("\nDataset Shape:", df.shape)
    print("\nMissing Values:\n")
    print(df.isnull().sum())