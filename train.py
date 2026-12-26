"""Chạy thí nghiệm đầy đủ từ dữ liệu UCI và lưu kết quả để đối chiếu."""

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from air_quality.data import ROOT, THRESHOLD, dataset, load_uci, subindices, target
from air_quality.experiment import FOREST, SEED, TEST_START, evaluate, fit_models


def run():
    raw = load_uci()
    x, y = dataset(raw)
    train = x.index < TEST_START
    x_train, y_train = x.loc[train], y.loc[train]
    x_test, y_test = x.loc[~train], y.loc[~train]
    print(f"UCI: {len(raw)} | Train: {len(y_train)} | Test: {len(y_test)}", flush=True)
    regressors, classifiers, winner, cv = fit_models(x_train, y_train)
    reg, clf, predictions = evaluate(x_test, y_test, regressors, classifiers)

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    joblib.dump({
        "regressor": regressors[FOREST], "classifier": classifiers[winner], "name": winner,
    }, models / "air_quality.joblib", compress=3)

    importance = permutation_importance(
        regressors[FOREST], x_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=5, random_state=SEED,
    )
    ranks = pd.DataFrame({
        "delta_mae": importance.importances_mean,
        "std": importance.importances_std,
    }, index=x.columns).sort_values("delta_mae", ascending=False)
    groups = {"train": y_train, "test": y_test}
    parts = pd.DataFrame({
        key: {"start": s.index.min(), "end": s.index.max(), "n": len(s),
              "mean_score": s.mean(), "positive": (s > THRESHOLD).sum(),
              "share_positive": (s > THRESHOLD).mean()}
        for key, s in groups.items()
    }).T
    idx = subindices(raw.loc[y.index])
    print("Valid labels:", target(raw).count(), "| CO > NO2:", (idx.CO > idx.NO2).sum())
    print("Selected classifier:", winner)
    print(cv[cv.selected].to_string(index=False))
    print(reg.round(4).to_string(), clf.round(4).to_string(), sep="\n")
    print(ranks.round(3).to_string())

    cv.to_csv(output / "validation.csv", index=False, float_format="%.8f")
    for name, frame in {
        "regression": reg, "classification": clf, "predictions": predictions,
        "importance": ranks, "split": parts,
    }.items():
        frame.to_csv(output / f"{name}.csv", float_format="%.8f")
    from air_quality.plots import make_plots

    make_plots(raw, y, predictions, ranks, winner, output / "figures")


if __name__ == "__main__":
    run()
