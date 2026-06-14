import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

mat = pd.read_csv("data/student-mat.csv", sep=";")
por = pd.read_csv("data/student-por.csv", sep=";")
mat["course"] = "math"
por["course"] = "portuguese"
df = pd.concat([mat, por], ignore_index=True).drop_duplicates().reset_index(drop=True)
df["passed"] = (df["G3"] >= 10).astype(int)

# distribusi kelas
counts = df["passed"].value_counts()
plt.figure()
plt.bar(["Not Passed", "Passed"], [counts[0], counts[1]], color=["#c0623a", "#2a9d6e"])
plt.title("Class Distribution: Student Pass vs Not Passed")
plt.xlabel("Pass Status")
plt.ylabel("Number of Students")
plt.savefig("chart_distribusi_kelas.png", dpi=150)
plt.show()

# distribusi g3
plt.figure()
plt.hist(df["G3"], bins=21, range=(0,20), color="#6da8c9", edgecolor="white")
df["G3"].plot(kind="kde", color="#2b6cb0")
plt.axvline(x=10, color="red", linestyle="--", label="Pass threshold (10)")
plt.title("Distribution of Final Grade (G3)")
plt.xlabel("Final Grade")
plt.ylabel("Count")
plt.legend()
plt.savefig("chart_distribusi_g3.png", dpi=150)
plt.show()

# absensi dan studytime
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df.boxplot(column="absences", by="passed", ax=axes[0])
axes[0].set_title("Absences by Pass Status")
axes[0].set_xticklabels(["Not Passed", "Passed"])
axes[0].set_xlabel("Pass Status")
axes[0].set_ylabel("Number of Absences")
plt.suptitle("")
df.boxplot(column="studytime", by="passed", ax=axes[1])
axes[1].set_title("Weekly Study Time by Pass Status")
axes[1].set_xticklabels(["Not Passed", "Passed"])
axes[1].set_xlabel("Pass Status")
axes[1].set_ylabel("Study Time Level (1-4)")
plt.suptitle("")
plt.tight_layout()
plt.savefig("chart_absensi_studytime.png", dpi=150)
plt.show()

# heatmap korelasi
cols = ["age", "studytime", "failures", "absences", "G1", "G2", "G3", "passed"]
corr = df[cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5)
plt.title("Correlation Heatmap (Selected Features)")
plt.tight_layout()
plt.savefig("chart_heatmap.png", dpi=150)
plt.show()

# perbandingan model
with open("models/metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)

labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
keys = ["accuracy", "precision", "recall", "f1_score"]
lr_vals = [metrics["models"]["logistic_regression"][k] for k in keys]
rf_vals = [metrics["models"]["random_forest"][k] for k in keys]
x = range(len(labels))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar([i - width/2 for i in x], lr_vals, width, label="Logistic Regression", color="#2b4a8c")
plt.bar([i + width/2 for i in x], rf_vals, width, label="Random Forest", color="#c0623a")
plt.title("Model Comparison on Test Set")
plt.xticks(list(x), labels)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.legend()
plt.savefig("chart_perbandingan_model.png", dpi=150)
plt.show()

# confusion matrix
num_cols = ["age","Medu","Fedu","traveltime","studytime","failures","famrel","freetime","goout","Dalc","Walc","health","absences","G1","G2"]
cat_cols = ["school","sex","address","famsize","Pstatus","Mjob","Fjob","reason","guardian","schoolsup","famsup","paid","activities","nursery","higher","internet","romantic","course"]

X = df[num_cols + cat_cols]
y = df["passed"]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe_lr = joblib.load("models/logistic_regression.joblib")
y_pred = pipe_lr.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Passed", "Passed"],
            yticklabels=["Not Passed", "Passed"])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("chart_confusion_matrix.png", dpi=150)
plt.show()

# pass rate by failures
pass_rate = df.groupby("failures")["passed"].mean()
plt.figure()
plt.bar(pass_rate.index.astype(str), pass_rate.values, color="#6b6ba8")
plt.title("Pass Rate by Number of Past Failures")
plt.xlabel("Past Class Failures")
plt.ylabel("Pass Rate")
plt.ylim(0, 1)
plt.savefig("chart_pass_rate.png", dpi=150)
plt.show()