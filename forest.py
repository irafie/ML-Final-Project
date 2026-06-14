import pandas as pd
import joblib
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

def buat_pipeline():
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
    return Pipeline([("pre", pre), ("model", model)])

def train():
    df = load_data()
    X = df[num_cols + cat_cols]
    y = df["passed"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = buat_pipeline()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")

    print("Random Forest:")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"  Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"  Recall   : {recall_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"  F1       : {f1_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"  CV F1    : {cv.mean():.3f}")
    print(classification_report(y_test, y_pred, target_names=["Tidak Lulus", "Lulus"], zero_division=0))

    joblib.dump(pipe, "models/random_forest.joblib")

if __name__ == "__main__":
    train()
