"""CodSoft ML Internship, Task 3: Customer Churn Prediction."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEXT = ["Geography", "Gender"]
NUMBERS = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
           "HasCrCard", "IsActiveMember", "EstimatedSalary"]


def build(classifier):
    prep = ColumnTransformer([("num", StandardScaler(), NUMBERS),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), TEXT)])
    return Pipeline([("prep", prep), ("clf", classifier)])


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)

    df = pd.read_csv("data/Churn_Modelling.csv")
    x, y = df[TEXT + NUMBERS], df["Exited"]
    print(f"Customers: {len(df)}, churned: {y.mean():.1%}")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, probs = [], {}
    for name, clf in models.items():
        probs[name] = cross_val_predict(build(clf), x_train, y_train, cv=cv,
                                        method="predict_proba")[:, 1]
        rows.append({"model": name, "cv_roc_auc": roc_auc_score(y_train, probs[name])})
    table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    print(table.to_string(index=False))
    table.to_csv(out / "model_comparison.csv", index=False)

    name = table.iloc[0]["model"]
    precision, recall, cuts = precision_recall_curve(y_train, probs[name])
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    threshold = float(cuts[np.argmax(f1[:-1])])

    model = build(models[name]).fit(x_train, y_train)
    joblib.dump({"model": model, "threshold": threshold}, out / "churn_model.joblib", compress=3)

    prob = model.predict_proba(x_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    report = (f"Model: {name}\nThreshold: {threshold:.3f}\n"
              f"Test ROC-AUC: {roc_auc_score(y_test, prob):.4f}\n\n"
              + classification_report(y_test, pred, target_names=["stayed", "churned"]))
    print("\n" + report)
    (out / "test_report.txt").write_text(report, encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["stayed", "churned"], cmap="Blues")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
