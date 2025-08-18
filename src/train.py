import os
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# ----------------------------
# 1. Load dataset
# ----------------------------
iris = load_iris()
X = iris.data      # shape (150, 4)
y = iris.target    # shape (150,)
print("Features:", iris.feature_names)
print("Targets:", iris.target_names)

# ----------------------------
# 2. Split dataset
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 3. Train model
# ----------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# 4. Evaluate
# ----------------------------
y_pred = model.predict(X_test)

print("Predictions (first 5):", y_pred[:5])
print("True labels (first 5):", y_test[:5])

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# ----------------------------
# 5. Save outputs
# ----------------------------
os.makedirs("outputs", exist_ok=True)

# Save confusion matrix as PNG
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
disp.figure_.savefig("outputs/confusion_matrix.png")
plt.close()

# Save trained model
joblib.dump(model, "outputs/model.joblib")

print("Saved confusion matrix to outputs/confusion_matrix.png")
print("Saved model to outputs/model.joblib")
