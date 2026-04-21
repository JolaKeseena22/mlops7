import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from flaml import AutoML
from sklearn.metrics import accuracy_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

automl = AutoML()

settings = {
    "time_budget": 30,
    "metric": "accuracy",
    "task": "classification",
    "log_file_name": "iris_automl.log",
    "estimator_list": ["rf", "extra_tree", "sgd", "lrl1"],
}

print("Starting FLAML AutoML...")
automl.fit(X_train=X_train, y_train=y_train, **settings)

print(f"\nBest algorithm found: {automl.best_estimator}")
print(f"Best hyperparameter config: {automl.best_config}")
print(f"Best accuracy on validation data: {1 - automl.best_loss:.4f}")

predictions = automl.predict(X_test)
print(f"Test Set Accuracy: {accuracy_score(y_test, predictions):.4f}")
