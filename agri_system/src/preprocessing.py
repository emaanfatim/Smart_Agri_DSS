"""
preprocessing.py
----------------
Data Engineering Layer for the Smart Agriculture Decision Support System.
Handles dataset loading, cleaning, feature engineering, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

# ─────────────────────────────────────────────
#  Generate synthetic agricultural dataset
# ─────────────────────────────────────────────
def generate_dataset(n_samples: int = 2200, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic crop dataset when a real CSV is unavailable.
    Features mirror the Kaggle Crop Recommendation dataset structure.
    """
    rng = np.random.RandomState(random_state)

    crops = {
        "rice":        dict(N=(60,100), P=(30,60),  K=(30,60),  temp=(20,28), hum=(70,90), ph=(5.5,6.5), rain=(150,250)),
        "wheat":       dict(N=(80,120), P=(30,60),  K=(30,50),  temp=(10,20), hum=(40,65), ph=(6.0,7.5), rain=(60,120)),
        "maize":       dict(N=(60,100), P=(50,80),  K=(40,80),  temp=(18,28), hum=(55,75), ph=(5.5,7.0), rain=(60,110)),
        "chickpea":    dict(N=(30,60),  P=(50,80),  K=(40,70),  temp=(15,25), hum=(14,22), ph=(6.0,8.0), rain=(50,100)),
        "lentil":      dict(N=(15,40),  P=(50,80),  K=(15,35),  temp=(14,24), hum=(14,25), ph=(6.0,8.0), rain=(30,70)),
        "pomegranate": dict(N=(15,35),  P=(15,35),  K=(15,35),  temp=(18,28), hum=(85,95), ph=(6.5,7.5), rain=(100,140)),
        "banana":      dict(N=(80,120), P=(60,100), K=(40,80),  temp=(24,32), hum=(75,95), ph=(5.5,7.0), rain=(100,200)),
        "mango":       dict(N=(15,35),  P=(10,30),  K=(10,35),  temp=(24,32), hum=(40,60), ph=(5.5,7.0), rain=(90,180)),
        "cotton":      dict(N=(100,140),P=(40,80),  K=(20,50),  temp=(24,32), hum=(60,80), ph=(6.0,8.0), rain=(60,110)),
        "sugarcane":   dict(N=(150,200),P=(40,80),  K=(150,200),temp=(22,32), hum=(65,85), ph=(6.5,7.5), rain=(120,200)),
    }

    rows = []
    per_crop = n_samples // len(crops)
    for crop, params in crops.items():
        for _ in range(per_crop):
            row = {feat: rng.uniform(lo, hi) for feat, (lo, hi) in params.items()}
            # yield: rough linear combo with noise (tonnes/ha)
            row["yield"] = (
                0.012 * row["N"] + 0.008 * row["P"] + 0.006 * row["K"]
                + 0.05 * row["temp"] + 0.002 * row["rain"]
                + rng.normal(0, 0.3)
            )
            row["yield"] = max(0.5, row["yield"])
            row["crop"] = crop
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  Main preprocessing pipeline
# ─────────────────────────────────────────────
class DataPipeline:
    """End-to-end preprocessing pipeline."""

    FEATURE_COLS = ["N", "P", "K", "temp", "hum", "ph", "rain"]
    TARGET_CLS   = "crop"
    TARGET_REG   = "yield"

    def __init__(self, csv_path: str | None = None):
        self.csv_path   = csv_path
        self.scaler     = StandardScaler()
        self.le         = LabelEncoder()
        self.df_raw     = None
        self.df_clean   = None

    # ── Load ──────────────────────────────────
    def load(self) -> "DataPipeline":
        if self.csv_path and os.path.exists(self.csv_path):
            self.df_raw = pd.read_csv(self.csv_path)
            # Rename common Kaggle column names to our schema
            rename_map = {
                "label": "crop", "temperature": "temp",
                "humidity": "hum", "rainfall": "rain",
            }
            self.df_raw.rename(columns=rename_map, inplace=True)
        else:
            print("[INFO] No CSV found – generating synthetic dataset.")
            self.df_raw = generate_dataset()
        return self

    # ── Clean ─────────────────────────────────
   # ── Clean ─────────────────────────────────
    def clean(self) -> "DataPipeline":
        df = self.df_raw.copy()
        # Drop duplicates
        df.drop_duplicates(inplace=True)
        # If yield column missing (Kaggle dataset), synthesise it
        if self.TARGET_REG not in df.columns:
            rng = np.random.RandomState(42)
            df[self.TARGET_REG] = (
                0.012 * df["N"] + 0.008 * df["P"] + 0.006 * df["K"]
                + 0.05 * df["temp"] + 0.002 * df["rain"]
                + rng.normal(0, 0.3, len(df))
            ).clip(lower=0.5)
        # Fill numeric NaNs with column median
        for col in self.FEATURE_COLS + [self.TARGET_REG]:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        # Fill categorical NaNs with mode
        if df[self.TARGET_CLS].isnull().any():
            df[self.TARGET_CLS] = df[self.TARGET_CLS].fillna(df[self.TARGET_CLS].mode()[0])
        # IQR-based outlier capping
        for col in self.FEATURE_COLS:
            if col in df.columns:
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        self.df_clean = df
        return self

    # ── Split & Scale ─────────────────────────
    def split(self, test_size: float = 0.2, random_state: int = 42):
        df = self.df_clean
        X  = df[self.FEATURE_COLS].values
        y_cls = self.le.fit_transform(df[self.TARGET_CLS].values)
        y_reg = df[self.TARGET_REG].values

        X_scaled = self.scaler.fit_transform(X)

        X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(
            X_scaled, y_cls, y_reg,
            test_size=test_size, random_state=random_state, stratify=y_cls
        )
        return X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te

    # ── Convenience ───────────────────────────
    def get_feature_names(self):
        return self.FEATURE_COLS

    def get_class_names(self):
        return list(self.le.classes_)

    def transform_single(self, values: list) -> np.ndarray:
        """Scale a single sample (list of 7 feature values)."""
        return self.scaler.transform([values])
