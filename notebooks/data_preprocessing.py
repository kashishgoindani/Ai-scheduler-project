"""
01_data_preprocessing.py
Intelligent Adaptive Study Planner - Phase 1: Data Collection & Preprocessing
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. GENERATE / LOAD DATASET
# ─────────────────────────────────────────────

def generate_sample_dataset(n_samples: int = 1000, save_path: str = "../data/student_performance.csv") -> pd.DataFrame:
    """
    Generate a realistic synthetic student performance dataset.
    Replace this with a real Kaggle dataset when available.
    """
    np.random.seed(42)

    subjects = ["Math", "Science", "English", "History", "CS"]

    data = {
        "student_id":        np.arange(1, n_samples + 1),
        "age":               np.random.randint(15, 22, n_samples),
        "gender":            np.random.choice(["Male", "Female"], n_samples),
        "study_hours_day":   np.round(np.random.uniform(0.5, 8.0, n_samples), 1),
        "attendance_pct":    np.round(np.random.uniform(50, 100, n_samples), 1),
        "prev_grade":        np.round(np.random.uniform(40, 100, n_samples), 1),
        "sleep_hours":       np.round(np.random.uniform(4, 9, n_samples), 1),
        "extra_activities":  np.random.choice([0, 1], n_samples),
        "internet_access":   np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
        "parental_support":  np.random.choice(["Low", "Medium", "High"], n_samples),
        "weak_subject":      np.random.choice(subjects, n_samples),
    }

    df = pd.DataFrame(data)

    # Derive final_grade with realistic noise
    df["final_grade"] = (
        0.35 * df["study_hours_day"] * 10
        + 0.25 * df["attendance_pct"]
        + 0.20 * df["prev_grade"]
        + 0.10 * df["sleep_hours"] * 5
        + np.random.normal(0, 5, n_samples)
    ).clip(0, 100).round(1)

    # Performance label
    df["performance"] = pd.cut(
        df["final_grade"],
        bins=[0, 50, 65, 80, 100],
        labels=["Poor", "Average", "Good", "Excellent"]
    )

    # Inject ~5 % missing values for realism
    for col in ["study_hours_day", "sleep_hours", "attendance_pct"]:
        mask = np.random.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[INFO] Dataset saved → {save_path}  ({n_samples} rows)")
    return df


def load_dataset(path: str = "../data/student_performance.csv") -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"[INFO] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
        return df
    print("[WARN] Dataset not found – generating synthetic data …")
    return generate_sample_dataset(save_path=path)


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────

def eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 55)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 55)
    print(f"\nShape          : {df.shape}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")

    print("\nPerformance Distribution:")
    if "performance" in df.columns:
        print(df["performance"].value_counts())

    print("\nWeak Subject Distribution:")
    if "weak_subject" in df.columns:
        print(df["weak_subject"].value_counts())


# ─────────────────────────────────────────────
# 3. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline.
    Returns X_train, X_test, y_train, y_test, feature_names, label_encoder.
    """
    print("\n[STEP] Preprocessing …")
    df = df.copy()

    # ── 3a. Handle missing values ──────────────────────────
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    for col in num_cols:
        if df[col].isnull().sum():
            df[col].fillna(df[col].median(), inplace=True)

    for col in cat_cols:
        if df[col].isnull().sum():
            df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"  ✔ Missing values handled (medians / modes)")

    # ── 3b. Encode categoricals ────────────────────────────
    le_dict = {}
    for col in ["gender", "parental_support", "weak_subject"]:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le

    # Encode target
    if "performance" in df.columns:
        le_target = LabelEncoder()
        df["performance_enc"] = le_target.fit_transform(df["performance"].astype(str))
    else:
        raise ValueError("Target column 'performance' not found.")

    print(f"  ✔ Categorical encoding complete")

    # ── 3c. Feature selection ──────────────────────────────
    drop_cols = ["student_id", "final_grade", "performance", "performance_enc"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values
    y = df["performance_enc"].values

    # ── 3d. Normalise ──────────────────────────────────────
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    print(f"  ✔ Features normalised  (shape: {X.shape})")

    # ── 3e. Train / test split ─────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  ✔ Split → train: {X_train.shape[0]}, test: {X_test.shape[0]}")

    # Save processed arrays
    os.makedirs("../data", exist_ok=True)
    np.save("../data/X_train.npy", X_train)
    np.save("../data/X_test.npy",  X_test)
    np.save("../data/y_train.npy", y_train)
    np.save("../data/y_test.npy",  y_test)
    print("  ✔ Processed arrays saved to ../data/")

    return X_train, X_test, y_train, y_test, feature_cols, le_target, scaler


# ─────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    df = load_dataset()
    eda(df)
    X_train, X_test, y_train, y_test, features, le, scaler = preprocess(df)

    print("\n[DONE] Preprocessing complete.")
    print(f"  Features used : {features}")
    print(f"  Classes       : {list(le.classes_)}")