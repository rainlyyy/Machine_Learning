"""Kiểm định cuốn chiếu theo tháng, chọn mô hình và đánh giá ngoài mẫu."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .data import THRESHOLD

SEED = 42
TEST_START = pd.Timestamp("2005-02-01")
FOREST = "Random Forest"
RF_CLASS = "Random Forest > 50"


def validation_folds(index):
    """Bốn tháng liền trước tập kiểm thử. Chỉ học từ các giờ trước tháng đánh giá."""
    folds = []
    for start in pd.date_range(end=TEST_START, periods=5, freq="MS")[:-1]:
        stop = start + pd.offsets.MonthBegin(1)
        train = np.flatnonzero(index < start)
        valid = np.flatnonzero((index >= start) & (index < stop))
        if not len(train) or not len(valid):
            raise ValueError(f"Thiếu dữ liệu trước hoặc trong tháng {start:%Y-%m}.")
        folds.append((train, valid))
    return folds


def pipeline(model):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if not isinstance(model, RandomForestRegressor):
        steps.append(("scaler", StandardScaler()))
    return Pipeline([*steps, ("model", model)])


def fit_models(x, y):
    """Chọn tham số trên tập phát triển và học lại trên toàn bộ tập này."""
    if x.index.max() >= TEST_START or not x.index.equals(y.index):
        raise ValueError("Kiểm tra mốc ngày và sự khớp nhau của X, y trước khi học.")
    folds = validation_folds(x.index)
    labels = (y > THRESHOLD).astype(int)
    regressors = {
        "Median": DummyRegressor(strategy="median").fit(x, y),
        "Ridge": pipeline(Ridge(alpha=1)).fit(x, y),
    }
    classifiers = {"Majority": DummyClassifier(strategy="most_frequent").fit(x, labels)}
    configs = {
        FOREST: (
            RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=SEED),
            {"model__min_samples_leaf": [2, 8], "model__max_features": [0.6, 1.0]},
        ),
        "Logistic Regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
        "LinearSVC": (LinearSVC(dual=False, random_state=SEED), {"model__C": [0.1, 1, 10]}),
        "SVC (RBF)": (SVC(kernel="rbf"), {"model__C": [0.1, 1, 10]}),
    }
    rows = []
    scores = {}
    for name, (estimator, grid) in configs.items():
        regression = name == FOREST
        metric = "neg_mean_absolute_error" if regression else "balanced_accuracy"
        search = GridSearchCV(pipeline(estimator), grid, cv=folds, scoring=metric, error_score="raise")
        search.fit(x, y if regression else labels)
        if regression:
            regressors[name] = search.best_estimator_
        else:
            classifiers[name] = search.best_estimator_
            scores[name] = search.best_score_
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            row = {
                "model": name,
                "params": ", ".join(f"{k.removeprefix('model__')}={v}" for k, v in params.items()),
                "metric": "MAE" if regression else metric,
                "selected": i == search.best_index_,
            }
            for j, (_, valid) in enumerate(folds):
                month = x.index[valid[0]].strftime("%Y-%m")
                row[month] = results[f"split{j}_test_score"][i] * (-1 if regression else 1)
            row["mean"] = results["mean_test_score"][i] * (-1 if regression else 1)
            rows.append(row)
    winner = max(scores, key=scores.get)
    return regressors, classifiers, winner, pd.DataFrame(rows)


def classification_metrics(actual, predicted, score):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, score),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def evaluate(x, y, regressors, classifiers):
    """Cùng một tập kiểm thử cho cả hai bài toán. AUC dùng điểm liên tục."""
    predictions = pd.DataFrame({"actual": y, "class": (y > THRESHOLD).astype(int)})
    regression, classification = {}, {}
    for name, model in regressors.items():
        pred = model.predict(x)
        predictions[name] = pred
        regression[name] = {
            "mae": mean_absolute_error(y, pred),
            "rmse": root_mean_squared_error(y, pred),
            "r2": r2_score(y, pred),
            "bias": (pred - y).mean(),
        }
    forest_score = predictions[FOREST]
    predictions[RF_CLASS] = (forest_score > THRESHOLD).astype(int)
    classification[RF_CLASS] = classification_metrics(
        predictions["class"], predictions[RF_CLASS], forest_score
    )
    for name, model in classifiers.items():
        pred = model.predict(x)
        if hasattr(model, "decision_function"):
            score = model.decision_function(x)
        else:
            score = model.predict_proba(x)[:, 1]
        predictions[name] = pred
        classification[name] = classification_metrics(predictions["class"], pred, score)
    reg = pd.DataFrame.from_dict(regression, orient="index")
    clf = pd.DataFrame.from_dict(classification, orient="index")
    return reg, clf, predictions
