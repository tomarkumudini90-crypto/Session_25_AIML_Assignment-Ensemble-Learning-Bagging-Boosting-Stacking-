# Import Libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.svm import SVC

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Model
svm = SVC()

# Parameter Grid
param_dist = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

# Random Search
random = RandomizedSearchCV(
    estimator=svm,
    param_distributions=param_dist,
    n_iter=5,
    cv=5,
    random_state=42
)

random.fit(X_train, y_train)

# Results DataFrame
results = pd.DataFrame(random.cv_results_)

print("Randomized Search Results")
print(results[["param_C", "param_kernel", "mean_test_score"]])

print("\nBest Parameters:")
print(random.best_params_)

print("\nBest Score:")
print(random.best_score_)

print("\nComparison with Grid Search:")
print("Random Search Best Parameters:", random.best_params_)
print("Random Search Best Score:", random.best_score_)