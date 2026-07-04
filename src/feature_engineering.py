import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

from src.logger import logger


class FeatureEngineering:

    def __init__(self):
        self.selected_features = None

    def correlation(self, X):
        """
        Compute correlation matrix.
        """
        logger.info("Calculating correlation matrix...")
        return X.corr()

    def remove_highly_correlated_features(self, X, threshold=0.90):
        """
        Remove highly correlated features.
        """
        logger.info("Removing highly correlated features...")

        corr_matrix = X.corr().abs()

        upper = corr_matrix.where(
            pd.np.triu(pd.np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        drop_columns = [
            column for column in upper.columns
            if any(upper[column] > threshold)
        ]

        logger.info(f"Dropped Features : {drop_columns}")

        X = X.drop(columns=drop_columns)

        return X

    def feature_importance(self, X, y):

        logger.info("Calculating feature importance...")

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )

        model.fit(X, y)

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        logger.info("Feature Importance Calculated.")

        return importance

    def select_features(self, X, y, top_n=None):
        """
        Select Top Features.
        """

        importance = self.feature_importance(X, y)

        if top_n is None:
            selected = importance["Feature"].tolist()
        else:
            selected = importance.head(top_n)["Feature"].tolist()

        self.selected_features = selected

        logger.info(f"Selected Features : {selected}")

        return X[selected]

    def save_selected_features(
        self,
        filepath="models/selected_features.pkl"
    ):

        if self.selected_features is not None:

            joblib.dump(self.selected_features, filepath)

            logger.info(
                f"Selected Features saved at {filepath}"
            )


if __name__ == "__main__":

    from src.data_loader import DataLoader
    from src.data_preprocessing import DataPreprocessor

    loader = DataLoader()

    df = loader.load_data()

    processor = DataPreprocessor(df)

    X_train_scaled, X_test_scaled, y_train, y_test = processor.preprocess()

    # Convert numpy array back to DataFrame
    X_train = pd.DataFrame(
        X_train_scaled,
        columns=df.drop("target", axis=1).columns
    )

    fe = FeatureEngineering()

    importance = fe.feature_importance(
        X_train,
        y_train
    )

    print("\nFeature Importance\n")
    print(importance)

    X_selected = fe.select_features(
        X_train,
        y_train,
        top_n=10
    )

    print("\nSelected Features")
    print(X_selected.head())

    fe.save_selected_features()