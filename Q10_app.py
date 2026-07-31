# train_model.py

import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(
    C=10,
    kernel="rbf"
)

model.fit(X_train, y_train)

joblib.dump(model, "iris_model.pkl")

print("Model Saved Successfully")


