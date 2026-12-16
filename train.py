"""So sánh các thuật toán phân loại cảm xúc.

Siêu tham số và mô hình được chọn trên tập validation. Tập test chỉ dùng để báo cáo.
Chỉ số chính là macro-F1 vì lớp "trung tính" rất ít: accuracy cao vẫn có thể bỏ sót lớp này.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from data import LABELS, load
from preprocess import clean, segment

ROOT = Path(__file__).parent
SEED = 42
MODELS = {
    "Baseline (lớp đông nhất)": (lambda **p: DummyClassifier(strategy="most_frequent"), {}),
    "Naive Bayes": (lambda **p: MultinomialNB(**p), {"alpha": [0.05, 0.1, 0.3, 1.0]}),
    "Logistic Regression": (lambda **p: LogisticRegression(max_iter=2000, **p),
                            {"C": [1, 3, 10], "class_weight": [None, "balanced"]}),
    "Linear SVM": (lambda **p: LinearSVC(random_state=SEED, **p),
                   {"C": [0.1, 0.3, 1], "class_weight": [None, "balanced"]}),
    "Random Forest": (lambda **p: RandomForestClassifier(300, n_jobs=-1, random_state=SEED, **p),
                      {"min_samples_leaf": [1, 3], "class_weight": [None, "balanced_subsample"]}),
}


def build(make, params):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+"),
                         make(**params))


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    train, val, test = load("train"), load("validation"), load("test")
    print("Số câu:", len(train), len(val), len(test))
    print("Phân bố nhãn (train):", train.label.value_counts(normalize=True).round(3).to_dict())

    rows, best = [], None
    for prep_name, prep in (("không tách từ", clean), ("tách từ", segment)):
        x_train, x_val, x_test = (d.text.map(prep) for d in (train, val, test))
        for name, (make, grid) in MODELS.items():
            fitted = []
            for params in ParameterGrid(grid):
                model = build(make, params).fit(x_train, train.label)
                fitted.append((f1_score(val.label, model.predict(x_val), average="macro"), params, model))
            score, params, model = max(fitted, key=lambda r: r[0])
            pred = model.predict(x_test)
            rows.append({"tiền xử lý": prep_name, "mô hình": name, "tham số": str(params),
                         "val macro-F1": score, "test macro-F1": f1_score(test.label, pred, average="macro"),
                         "test accuracy": accuracy_score(test.label, pred)})
            print(rows[-1])
            if best is None or score > best[0]:
                best = (score, name, prep_name, model, pred, x_test)

    table = pd.DataFrame(rows).round(4)
    table.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    _, name, prep_name, model, pred, x_test = best
    report = classification_report(test.label, pred, target_names=LABELS, digits=3)
    (out / "best_report.txt").write_text(f"{name}, {prep_name}\n\n{report}", encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(test.label, pred, display_labels=LABELS, cmap="Blues")
    plt.title(f"{name} ({prep_name})")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=130)
    wrong = test.assign(dự_đoán=pred)[pred != test.label]
    wrong.to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")
    joblib.dump({"model": model, "segment": prep_name == "tách từ"}, ROOT / "models" / "best.joblib")
    (out / "best.json").write_text(json.dumps({"model": name, "preprocess": prep_name}, ensure_ascii=False), encoding="utf-8")
    print(table.to_string(), "\n\nTốt nhất trên validation:", name, prep_name, "\n", report)


if __name__ == "__main__":
    main()
