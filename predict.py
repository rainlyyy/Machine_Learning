"""Dự đoán cho tệp CSV chỉ gồm thời gian và tám số đo tại cùng giờ."""

import argparse

import joblib
import numpy as np
import pandas as pd

from air_quality.data import INPUTS, ROOT, SENSORS, THRESHOLD, features


def predict(frame, bundle):
    required = ["timestamp", *INPUTS]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột {sorted(missing)}")
    data = frame[required].copy()
    data.index = pd.to_datetime(data.pop("timestamp"), format="%Y-%m-%d %H:%M:%S")
    if data.empty or data.index.hasnans:
        raise ValueError("Cần ít nhất một dòng và thời gian hợp lệ cho từng dòng.")
    x = features(data)
    if x[SENSORS].isna().all(axis=1).any() or np.isinf(x).any().any():
        raise ValueError("Mỗi dòng cần ít nhất một tín hiệu PT08 và không chứa giá trị vô hạn.")
    score = bundle["regressor"].predict(x)
    return pd.DataFrame({
        "score_rf": score,
        "class_rf": (score > THRESHOLD).astype(int),
        "class_direct": bundle["classifier"].predict(x),
    }, index=x.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Xem định dạng trong examples/sensors.csv")
    args = parser.parse_args()
    model_path = ROOT / "models" / "air_quality.joblib"
    if not model_path.exists():
        parser.error("Hãy chạy python train.py trước.")
    # Chỉ đọc tệp mô hình do chính dự án tạo ở máy cục bộ.
    models = joblib.load(model_path)
    print("class_direct =", models["name"])
    print(predict(pd.read_csv(args.csv), models).to_csv(float_format="%.4f", lineterminator="\n"), end="")
