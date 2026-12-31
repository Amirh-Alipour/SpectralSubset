"""Column definitions and training-only preprocessing."""

from io import BytesIO
import subprocess, zipfile
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# UCI archive, file(s), target, first input, exclusive end
spec = {
    "Arrhythmia": (5, "arrhythmia.data", -1, 0, -1),
    "Audiology": (
        8,
        "audiology.standardized.data audiology.standardized.test",
        -1,
        0,
        -2,
    ),
    "Australian": (143, "australian.dat", -1, 0, -1),
    "Balance": (12, "balance-scale.data", 0, 1, None),
    "Balloons": (13, "adult+stretch.data", -1, 0, -1),
    "Breast": (14, "breast-cancer.data", 0, 1, None),
    "Wisconsin": (15, "breast-cancer-wisconsin.data", -1, 1, -1),
    "Car": (19, "car.data", -1, 0, -1),
    "Votes": (105, "house-votes-84.data", 0, 1, None),
    "Dermatology": (33, "dermatology.data", -1, 0, -1),
    "Glass": (42, "glass.data", -1, 1, -1),
    "Hepatitis": (46, "hepatitis.data", 0, 1, None),
    "Segment": (50, "segmentation.data segmentation.test", 0, 1, None),
    "Iris": None,
    "Letters": (59, "letter-recognition.data", 0, 1, None),
    "Fourier": (72, "mfeat-fou", None, 0, None),
    "Karhunen": (72, "mfeat-kar", None, 0, None),
    "Musk1": (74, "clean1.data.Z", -1, 2, -1),
    "Musk2": (75, "clean2.data.Z", -1, 2, -1),
    "Zoo": (111, "zoo.data", -1, 1, -1),
    "Ionosphere": (52, "ionosphere.data", -1, 0, -1),
    "Sonar": (151, "sonar.all-data", -1, 0, -1),
}


def load(name):
    if name == "Iris":
        X, y = load_iris(return_X_y=True, as_frame=True)
        return X, y.to_numpy(), None
    i, files, target, start, end = spec[name]
    parts = []
    with zipfile.ZipFile(f"data/{i}.zip") as z:
        for f in files.split():
            raw = z.read(f)
            if f.endswith(".Z"):
                raw = subprocess.check_output(["gzip", "-dc"], input=raw)
            parts.append(
                pd.read_csv(
                    BytesIO(raw),
                    header=None,
                    na_values="?",
                    skipinitialspace=True,
                    sep=r"\s+" if i in (72, 143) else ",",
                    skiprows=5 if i == 50 else 0,
                )
            )
    a = pd.concat(parts, ignore_index=True)
    y = np.repeat(np.arange(10), 200) if i == 72 else pd.factorize(a.iloc[:, target])[0]
    groups = a.iloc[:, 0].to_numpy() if i in (74, 75) else None
    assert min(y) >= 0 and len(y) == len(a)
    return a.iloc[:, start:end], y, groups


def prepare(X, train, test):
    a, b = X.iloc[train].copy(), X.iloc[test].copy()
    cats = a.select_dtypes(exclude="number").columns
    if len(cats):
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        a[cats] = enc.fit_transform(a[cats])
        b[cats] = enc.transform(b[cats])
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    return scale.fit_transform(imp.fit_transform(a.to_numpy())), scale.transform(
        imp.transform(b.to_numpy())
    )


if __name__ == "__main__":
    for name in spec:
        X, y, g = load(name)
        prepare(X, np.arange(len(y) // 2), np.arange(len(y) // 2, len(y)))
        print(name, *X.shape, len(set(y)), np.bincount(y).min())
