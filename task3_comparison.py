
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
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
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split into training (60%) and temporary data (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Split temporary data equally into validation (20%) and test (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 4. Preprocessing
def create_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# 5. Define six candidate models
candidates = [
    ("KNN", 3, KNeighborsClassifier(n_neighbors=3)),
    ("KNN", 5, KNeighborsClassifier(n_neighbors=5)),
    ("KNN", 9, KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree", 3, DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree", 5, DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree", 8, DecisionTreeClassifier(max_depth=8, random_state=42))
]

results = []

# 6. Train and evaluate candidates on validation data
print("\nValidation Results")

for name, setting, classifier in candidates:

    pipeline = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    val_predicted = pipeline.predict(X_val)
    val_f1 = f1_score(y_val, val_predicted, zero_division=0)

    print(f"{name} (setting={setting}) - Validation F1: {val_f1:.3f}")

    results.append({
        "name": name,
        "setting": setting,
        "f1": val_f1,
        "pipeline": pipeline
    })

# 7. Select candidate with highest validation F1
best = max(results, key=lambda item: item["f1"])

print("\nChosen Classifier:", best["name"])
print("Selected Setting:", best["setting"])
print("Best Validation F1:", round(best["f1"], 3))

# 8. Evaluate only the selected model on test data
best_pipeline = best["pipeline"]

test_predicted = best_pipeline.predict(X_test)
test_probability = best_pipeline.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, test_predicted)
tn, fp, fn, tp = cm.ravel()

precision = precision_score(y_test, test_predicted, zero_division=0)
recall = recall_score(y_test, test_predicted, zero_division=0)
f1 = f1_score(y_test, test_predicted, zero_division=0)
roc_auc = roc_auc_score(y_test, test_probability)

print("\nFinal Test Results")
print("Confusion matrix:")
print(cm)

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(roc_auc, 3))

# 9. Conclusion
print("\nConclusion:")
print(
    f"The selected model missed {fn} actual subscribers "
    "by predicting them as non-subscribers (false negatives)."
)
print(
    f"Its recall is {recall:.3f}, meaning it identified "
    f"{recall * 100:.1f}% of actual subscribers. "
    "A higher recall would mean fewer actual subscribers are missed."
)
