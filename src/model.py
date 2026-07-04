from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from src.config import RANDOM_STATE
from src.logger import logger


class ModelFactory:
    """
    Factory class to initialize all machine learning models.
    """

    def __init__(self):

        self.models = {

            "Logistic Regression": LogisticRegression(
                random_state=RANDOM_STATE,
                max_iter=1000
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),

            "Random Forest": RandomForestClassifier(
                random_state=RANDOM_STATE
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=RANDOM_STATE
            ),

            "AdaBoost": AdaBoostClassifier(
                random_state=RANDOM_STATE
            ),

            "Extra Trees": ExtraTreesClassifier(
                random_state=RANDOM_STATE
            ),

            "Support Vector Machine": SVC(
                probability=True,
                random_state=RANDOM_STATE
            ),

            "K Nearest Neighbors": KNeighborsClassifier(),

            "Naive Bayes": GaussianNB(),

            "XGBoost": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                use_label_encoder=False
            ),

            "CatBoost": CatBoostClassifier(
                random_state=RANDOM_STATE,
                verbose=0
            ),

            "LightGBM": LGBMClassifier(
                random_state=RANDOM_STATE,
                verbose=-1
            )
        }

        logger.info("All models initialized successfully.")

    def get_models(self):
        """
        Returns dictionary of initialized models.
        """
        return self.models


if __name__ == "__main__":

    factory = ModelFactory()

    models = factory.get_models()

    print("\nAvailable Models:\n")

    for model_name in models.keys():
        print(model_name)