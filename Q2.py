# Import Libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Hyperparameters
C_values = [1, 10, 20]
kernels = ["linear", "rbf"]

best_accuracy = 0
best_C = None
best_kernel = None

print("SVM Manual Hyperparameter Tuning\n")

for C in C_values:
    for kernel in kernels:

        model = SVC(C=C, kernel=kernel)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        print(f"C = {C}, Kernel = {kernel} --> Accuracy = {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_C = C
            best_kernel = kernel

print("\nBest Parameters")
print("C =", best_C)
print("Kernel =", best_kernel)
print("Best Accuracy =", round(best_accuracy,4))