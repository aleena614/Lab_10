
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Read dataset
df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))

# 2. Select input columns
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train/test rows:", len(X_train), "/", len(X_test))

# 4. Preprocessing
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# 5. Evaluate Decision Tree at two depths
results = []

for depth in [4, 8]:

    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train model
    tree.fit(X_train, y_train)

    # Predictions
    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]

    # Calculate metrics
    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)
    roc_auc = roc_auc_score(y_test, probability)

    results.append((depth, f1, roc_auc))

    # Display results
    print(f"\nDecision Tree - Depth {depth}")

    print("Confusion matrix (2 x 2):")
    print(confusion_matrix(y_test, predicted))

    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(roc_auc, 3))

# 6. Comparison table
print("\nComparison Table")
print("Depth | F1-score | ROC-AUC")

for depth, f1, roc_auc in results:
    print(f"{depth:5} | {f1:8.3f} | {roc_auc:7.3f}")

# 7. Better test F1
if results[0][1] > results[1][1]:
    print("\nDepth 4 has the better test F1-score.")
elif results[1][1] > results[0][1]:
    print("\nDepth 8 has the better test F1-score.")
else:
    print("\nBoth depths have the same test F1-score.")
