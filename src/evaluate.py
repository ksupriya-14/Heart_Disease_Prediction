import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.logger import logger


class ModelEvaluator:
    """
    Evaluate classification models.
    """

    def __init__(self):
        logger.info("Model Evaluator Initialized.")

    def evaluate(self, model, X_test, y_test):
        """
        Evaluate a trained model.

        Parameters
        ----------
        model : Trained ML model
        X_test : Test Features
        y_test : Test Labels

        Returns
        -------
        metrics : dict
        """

        logger.info(f"Evaluating {model.__class__.__name__}")

        # Prediction
        y_pred = model.predict(X_test)

        # Probability Prediction (if available)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
        else:
            roc_auc = None

        # Metrics
        metrics = {

            "Accuracy": accuracy_score(y_test, y_pred),

            "Precision": precision_score(
                y_test,
                y_pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_test,
                y_pred,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_test,
                y_pred,
                zero_division=0
            ),

            "ROC AUC": roc_auc,

            "Confusion Matrix": confusion_matrix(
                y_test,
                y_pred
            ),

            "Classification Report": classification_report(
                y_test,
                y_pred,
                zero_division=0
            )
        }

        logger.info(f"{model.__class__.__name__} evaluated successfully.")

        return metrics

    def compare_models(self, results):
        """
        Convert evaluation results into DataFrame.

        Parameters
        ----------
        results : dict

        Returns
        -------
        DataFrame
        """

        comparison = []

        for model_name, metrics in results.items():

            comparison.append({

                "Model": model_name,

                "Accuracy": metrics["Accuracy"],

                "Precision": metrics["Precision"],

                "Recall": metrics["Recall"],

                "F1 Score": metrics["F1 Score"],

                "ROC AUC": metrics["ROC AUC"]

            })

        comparison_df = pd.DataFrame(comparison)

        comparison_df.sort_values(
            by="Accuracy",
            ascending=False,
            inplace=True
        )

        comparison_df.reset_index(drop=True, inplace=True)

        return comparison_df


if __name__ == "__main__":

    print("Run train.py to evaluate models.")