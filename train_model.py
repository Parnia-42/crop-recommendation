"""
بازتولید روش مقاله:
A Machine Learning-Enabled System for Crop Recommendation

مراحل: خواندن دیتاست Kaggle، حذف خالی/تکراری، نرمال‌سازی، تقسیم آموزش/آزمون،
آموزش پنج الگوریتم مقاله و ذخیره بهترین مدل با Joblib.
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df = pd.read_csv("crop.csv")
print("ابعاد دیتاست:", df.shape)
df = df.dropna().drop_duplicates()

X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("آموزش:", X_train.shape, " آزمون:", X_test.shape)

# نرمال‌سازی داخل Pipeline انجام می‌شود تا در فاز اجرا هم خودکار اعمال شود
models = {
    "GNB": GaussianNB(),
    "SVM": SVC(kernel="rbf"),
    "RF": RandomForestClassifier(n_estimators=100, random_state=42),
    "DT": DecisionTreeClassifier(random_state=42),
    "LR": LogisticRegression(max_iter=1000),
}

results = []
best_name, best_model, best_acc = None, None, -1
for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, pred)
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1": f1_score(y_test, pred, average="weighted", zero_division=0),
    })
    print(f"{name}: Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, pipe, acc

pd.DataFrame(results).to_csv("results.csv", index=False)
print("\nبهترین مدل:", best_name, "با دقت:", round(best_acc, 4))
print(classification_report(y_test, best_model.predict(X_test), zero_division=0))
joblib.dump(best_model, "best_model.joblib")
print("مدل ذخیره شد: best_model.joblib")
