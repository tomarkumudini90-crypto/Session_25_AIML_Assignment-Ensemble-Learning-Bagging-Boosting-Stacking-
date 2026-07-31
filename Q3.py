# Import Libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# SVM Model
svm = SVC()

# Parameter Grid
param_grid = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

# Grid Search
grid = GridSearchCV(
    estimator=svm,
    param_grid=param_grid,
    cv=5
)

grid.fit(X_train, y_train)

# Results DataFrame
results = pd.DataFrame(grid.cv_results_)

print("Grid Search Results")
print(results[["param_C", "param_kernel", "mean_test_score"]])

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Score:")
print(grid.best_score_)