# Q6 - AdaBoost & Gradient Boosting

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# AdaBoost Classifier
# -------------------------
ada_model = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

ada_model.fit(X_train, y_train)

ada_pred = ada_model.predict(X_test)

ada_accuracy = accuracy_score(y_test, ada_pred)

print("AdaBoost Accuracy:", ada_accuracy)

# -------------------------
# Gradient Boosting Classifier
# -------------------------
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

gb_accuracy = accuracy_score(y_test, gb_pred)

print("Gradient Boosting Accuracy:", gb_accuracy)

# -------------------------
# Comparison
# -------------------------
print("\nModel Comparison")
print("------------------------")
print("AdaBoost Accuracy         :", ada_accuracy)
print("Gradient Boost Accuracy   :", gb_accuracy)

if ada_accuracy > gb_accuracy:
    print("\nBest Model: AdaBoost")
elif gb_accuracy > ada_accuracy:
    print("\nBest Model: Gradient Boosting")
else:
    print("\nBoth models performed equally.")