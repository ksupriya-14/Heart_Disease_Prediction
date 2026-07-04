import pandas as pd

from sklearn.model_selection import GridSearchCV

from src.data_loader import DataLoader
from src.data_preprocessing import DataPreprocessor
from src.model import ModelFactory
from src.hyperparameter import HyperParameterFactory
from src.evaluate import ModelEvaluator
from src.save_model import ModelSaver
from src.logger import logger


def main():

    logger.info("=" * 70)
    logger.info("Heart Disease Prediction Training Started")
    logger.info("=" * 70)

    # ---------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------

    loader = DataLoader()

    df = loader.load_data()

    # ---------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------

    processor = DataPreprocessor(df)

    X_train, X_test, y_train, y_test = processor.preprocess()

    # ---------------------------------------------------
    # Load Models
    # ---------------------------------------------------

    model_factory = ModelFactory()

    models = model_factory.get_models()

    # ---------------------------------------------------
    # Load Hyperparameters
    # ---------------------------------------------------

    param_factory = HyperParameterFactory()

    params = param_factory.get_params()

    # ---------------------------------------------------
    # Evaluator
    # ---------------------------------------------------

    evaluator = ModelEvaluator()

    # ---------------------------------------------------
    # Saver
    # ---------------------------------------------------

    saver = ModelSaver()

    # ---------------------------------------------------
    # Training Loop
    # ---------------------------------------------------

    results = {}

    best_model = None
    best_score = 0
    best_name = ""

    for model_name, model in models.items():

        logger.info(f"\nTraining {model_name}")

        grid = GridSearchCV(
            estimator=model,
            param_grid=params[model_name],
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_estimator = grid.best_estimator_

        logger.info(f"Best Parameters : {grid.best_params_}")

        metrics = evaluator.evaluate(
            best_estimator,
            X_test,
            y_test
        )

        results[model_name] = metrics

        accuracy = metrics["Accuracy"]

        logger.info(f"{model_name} Accuracy : {accuracy:.4f}")

        if accuracy > best_score:

            best_score = accuracy
            best_model = best_estimator
            best_name = model_name

    # ---------------------------------------------------
    # Save Best Model
    # ---------------------------------------------------

    saver.save_model(best_model)

    logger.info(f"\nBest Model : {best_name}")

    logger.info(f"Best Accuracy : {best_score:.4f}")

    # ---------------------------------------------------
    # Comparison Report
    # ---------------------------------------------------

    comparison = evaluator.compare_models(results)

    print("\n==============================")
    print("Model Comparison")
    print("==============================\n")

    print(comparison)

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    logger.info("Comparison report saved.")

    logger.info("=" * 70)
    logger.info("Training Completed Successfully")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()