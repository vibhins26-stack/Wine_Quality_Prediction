"""
Wine Quality Prediction
Task 1 - CODTECH Internship

Predicts whether a wine is "good" (quality >= 6) from its physicochemical
properties and compares three classification models.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening a window
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# 1. Load data (replace winequality.csv with the UCI/Kaggle file if you like;
#    it only needs the same columns and a 'quality' column)
df = pd.read_csv("winequality.csv")
print("Rows:", len(df), "| Columns:", df.shape[1])
print("Missing values:", int(df.isna().sum().sum()))

# 2. Target: good wine = quality >= 6
df["good"] = (df["quality"] >= 6).astype(int)
X = df.drop(columns=["quality", "good"])
y = df["good"]

# 3. Train/test split (80/20, stratified) and feature scaling
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

# 4. Train and compare models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
results, preds = [], {}
for name, model in models.items():
    model.fit(X_tr_s, y_tr)
    p = model.predict(X_te_s)
    preds[name] = p
    results.append({"model": name,
                    "accuracy": round(accuracy_score(y_te, p), 3),
                    "f1_score": round(f1_score(y_te, p), 3)})
res = pd.DataFrame(results).sort_values("accuracy", ascending=False)
res.to_csv(f"{OUT}/model_comparison.csv", index=False)
print(res.to_string(index=False))
best = res.iloc[0]["model"]

# 5. Charts
df["quality"].value_counts().sort_index().plot(kind="bar", color="#8E3B46", figsize=(6, 4))
plt.title("Wine Quality Distribution"); plt.xlabel("Quality score"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(f"{OUT}/quality_distribution.png", dpi=150); plt.close()

imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", color="#4C78A8", figsize=(7, 5))
plt.title("Feature Importance (Random Forest)")
plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=150); plt.close()
imp.sort_values(ascending=False).round(3).to_csv(f"{OUT}/feature_importance.csv", header=["importance"])

ConfusionMatrixDisplay(confusion_matrix(y_te, preds[best]),
                       display_labels=["Not good", "Good"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best}")
plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150); plt.close()

print(f"Best model: {best}")
print("Top features:", ", ".join(imp.sort_values(ascending=False).index[:3]))
