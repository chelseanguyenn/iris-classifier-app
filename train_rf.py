from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split data (optional, for validation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Random Forest model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

# Optionally, print accuracy on test set
print("Test accuracy:", clf.score(X_test, y_test))

# Save the trained model to file
joblib.dump(clf, "rf_model.sav")
print("Model saved to rf_model.sav")
