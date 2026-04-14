import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from boosting import SimpleBoosting

# 1. Load dataset from sklearn
data = load_wine()
X = data.data
y = data.target

# 2. Convert labels (0 → -1)
y = np.where(y == 0, -1, 1)

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train boosting model
model = SimpleBoosting(n_estimators=10)
model.fit(X_train, y_train)

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))