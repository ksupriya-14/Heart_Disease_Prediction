from src.logger import logger


class HyperParameterFactory:
    """
    Factory class to provide hyperparameter grids for ML models.
    """

    def __init__(self):

        self.params = {

            "Logistic Regression": {
                "C": [0.01, 0.1, 1, 10],
                "solver": ["liblinear", "lbfgs"]
            },

            "Decision Tree": {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10]
            },

            "Random Forest": {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2]
            },

            "Gradient Boosting": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.1],
                "max_depth": [3, 5]
            },

            "AdaBoost": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.1, 1]
            },

            "Extra Trees": {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20]
            },

            "Support Vector Machine": {
                "C": [0.1, 1, 10],
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"]
            },

            "K Nearest Neighbors": {
                "n_neighbors": [3, 5, 7, 9],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"]
            },

            "Naive Bayes": {
                "var_smoothing": [1e-9, 1e-8, 1e-7]
            },

            "XGBoost": {
                "n_estimators": [100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "subsample": [0.8, 1.0]
            },

            "CatBoost": {
                "iterations": [100, 200],
                "depth": [4, 6, 8],
                "learning_rate": [0.01, 0.1]
            },

            "LightGBM": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.1],
                "max_depth": [-1, 5, 10]
            }
        }

        logger.info("Hyperparameter grids initialized successfully.")

    def get_params(self):
        """
        Returns all hyperparameter grids.
        """
        return self.params


if __name__ == "__main__":

    factory = HyperParameterFactory()

    params = factory.get_params()

    print("\nAvailable Hyperparameter Grids:\n")

    for model_name, grid in params.items():
        print(f"{model_name}")
        print(grid)
        print("-" * 50)