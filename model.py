import json
import os
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

num_cols = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2"
]
cat_cols = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic", "course"
]

def load_data():
    mat = pd.read_csv("data/student-mat.csv", sep=";")
    por = pd.read_csv("data/student-por.csv", sep=";")
    mat["course"] = "math"
    por["course"] = "portuguese"
    df = pd.concat([mat, por], ignore_index=True).drop_duplicates().reset_index(drop=True)
    df["passed"] = (df["G3"] >= 10).astype(int)
    return df

def buat_pipeline(estimator):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", estimator)])

def main():
    os.makedirs("models", exist_ok=True)

    print("load data...")
    df = load_data()
    print(f"total data: {len(df)}")

    X = df[num_cols + cat_cols]
    y = df["passed"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"),
    }

    hasil = {}
    best_name = None
    best_f1 = -1

    for nama, estimator in models.items():
        print(f"\ntraining {nama}...")
        pipe = buat_pipeline(estimator)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")

        m = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "cv_f1_mean": float(cv.mean()),
            "cv_f1_std": float(cv.std()),
            "classification_report": classification_report(y_test, y_pred, target_names=["Tidak Lulus", "Lulus"], zero_division=0)
        }
        hasil[nama] = m

        print(f"  accuracy: {m['accuracy']:.3f}, f1: {m['f1_score']:.3f}")
        joblib.dump(pipe, f"models/{nama}.joblib")

        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_name = nama

    joblib.dump(best_name, "models/best_model_name.joblib")

    out = {
        "best_model": best_name,
        "models": hasil,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test))
    }
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nbest model: {best_name}")

if __name__ == "__main__":
    main()
