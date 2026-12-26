"""Tải và chuẩn hóa dữ liệu UCI Air Quality, tạo đặc trưng và nhãn độc lập."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
RAW = ROOT / "data" / "raw" / "air+quality.zip"
CSV_HASH = "13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996"
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
INPUTS = SENSORS + ["T", "RH", "AH"]
REFERENCES = ["CO(GT)", "NO2(GT)"]
THRESHOLD = 50

# Bảng 2, Quyết định 1459/QĐ-TCMT (2019). Nồng độ đều theo µg/m³.
LEVELS = [0, 50, 100, 150, 200, 300, 400, 500]
CO_BP = [0, 10000, 30000, 45000, 60000, 90000, 120000, 150000]
NO2_BP = [0, 100, 200, 700, 1200, 2350, 3100, 3850]


def load_uci(path=RAW):
    """Tự tải một lần, kiểm tra nội dung CSV kể cả khi dùng bản đã lưu."""
    path = Path(path)
    archive = path.read_bytes() if path.exists() else None
    if archive is None:
        with urlopen(URL, timeout=90) as response:
            archive = response.read()
    with ZipFile(BytesIO(archive)) as z:
        csv = z.read("AirQualityUCI.csv")
    if sha256(csv).hexdigest() != CSV_HASH:
        raise ValueError("Nội dung AirQualityUCI.csv đã thay đổi. Hãy kiểm tra lại nguồn UCI.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)

    df = pd.read_csv(BytesIO(csv), sep=";", decimal=",", na_values=[-200])
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H.%M.%S")
    df.index.name = "timestamp"
    if df.index.has_duplicates or df.index.hasnans:
        raise ValueError("Mốc thời gian thiếu hoặc trùng lặp.")
    return df.sort_index()


def subindices(df):
    """Tính hai chỉ số thành phần. Không thay thế số đo tham chiếu bị thiếu."""
    ref = df[REFERENCES].mask(df[REFERENCES] < 0)
    return pd.DataFrame({
        "CO": np.interp(ref["CO(GT)"] * 1000, CO_BP, LEVELS),
        "NO2": np.interp(ref["NO2(GT)"], NO2_BP, LEVELS),
    }, index=df.index)


def target(df):
    """Lấy giá trị lớn hơn và làm tròn 0,5 lên. Thiếu một trong hai khí thì thiếu nhãn."""
    score = subindices(df).max(axis=1, skipna=False)
    return np.floor(score + 0.5).rename("score")


def features(df):
    """Chỉ dùng số đo và lịch tại giờ đang xét, không chuyển cột (GT) vào mô hình."""
    x = df[INPUTS].astype(float).replace(-200, np.nan).copy()
    angle = 2 * np.pi * df.index.hour / 24
    x["hour_sin"] = np.sin(angle)
    x["hour_cos"] = np.cos(angle)
    x["weekend"] = (df.index.dayofweek >= 5).astype(int)
    return x


def dataset(df):
    y = target(df)
    x = features(df)
    keep = y.notna() & x[SENSORS].notna().any(axis=1)
    return x.loc[keep], y.loc[keep].astype(int)
