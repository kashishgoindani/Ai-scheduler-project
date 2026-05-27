"""
02_ml_models.py
Intelligent Adaptive Study Planner - Phase 2: Machine Learning Model Training
Models: Logistic Regression, Decision Tree, Random Forest, kNN
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV

# ─────────────────────────────────────────────
# 1. LOAD PREPROCESSED DATA
# ─────────────────────────────────────────────

def load_data(data_dir: str = "../data"):
    X_train = np.load(f"{data_dir}/X_train.npy")
    X_test  = np.load(f"{data_dir}/X_test.npy")
    y_train = np.load(f"{data_dir}/y_train.npy")
    y_test  = np.load(f"{data_dir}/y_test.npy")
    print(f"[INFO] Data loaded — X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 2. MODEL DEFINITIONS
# ─────────────────────────────────────────────

def get_models() -> dict:
    """Return dict of model_name → (estimator, param_grid)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "C":       [0.01, 0.1, 1, 10],
                "solver":  ["lbfgs", "liblinear"],
                "penalty": ["l2"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "max_depth":        [3, 5, 7, 10, None],
                "min_samples_split": [2, 5, 10],
                "criterion":        ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [50, 100, 200],
                "max_depth":    [5, 10, None],
                "max_features": ["sqrt", "log2"],
            },
        ),
        "kNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7, 11, 15],
                "weights":     ["uniform", "distance"],
                "metric":      ["euclidean", "manhattan"],
            },
        ),
    }


# ─────────────────────────────────────────────
# 3. TRAINING WITH OPTIONAL GRID SEARCH
# ─────────────────────────────────────────────

def train_models(
    X_train, y_train,
    use_grid_search: bool = False,
    cv_folds: int = 5,
    save_dir: str = "../data/models",
) -> dict:
    """
    Train all models. Returns dict of model_name → fitted estimator.
    """
    os.makedirs(save_dir, exist_ok=True)
    models = get_models()
    trained = {}

    print("\n" + "=" * 55)
    print("MODEL TRAINING")
    print("=" * 55)

    for name, (estimator, param_grid) in models.items():
        print(f"\n▶  Training: {name}")

        if use_grid_search:
            clf = GridSearchCV(
                estimator, param_grid,
                cv=cv_folds, scoring="accuracy",
                n_jobs=-1, verbose=0,
            )
            clf.fit(X_train, y_train)
            best = clf.best_estimator_
            print(f"   Best params : {clf.best_params_}")
            print(f"   CV accuracy : {clf.best_score_:.4f}")
        else:
            best = estimator
            best.fit(X_train, y_train)
            cv_scores = cross_val_score(best, X_train, y_train, cv=cv_folds, scoring="accuracy")
            print(f"   CV accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        trained[name] = best

        # Persist model
        model_path = os.path.join(save_dir, f"{name.replace(' ', '_').lower()}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(best, f)
        print(f"   Saved → {model_path}")

    return trained


# ─────────────────────────────────────────────
# 4. LOAD SAVED MODELS
# ─────────────────────────────────────────────

def load_models(save_dir: str = "../data/models") -> dict:
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree":       "decision_tree.pkl",
        "Random Forest":       "random_forest.pkl",
        "kNN":                 "knn.pkl",
    }
    loaded = {}
    for name, fname in model_files.items():
        path = os.path.join(save_dir, fname)
        if os.path.exists(path):
            with open(path, "rb") as f:
                loaded[name] = pickle.load(f)
            print(f"  ✔ Loaded {name}")
        else:
            print(f"  ✗ Not found: {path}")
    return loaded


# ─────────────────────────────────────────────
# 5. QUICK ACCURACY SUMMARY
# ─────────────────────────────────────────────

def quick_summary(trained: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, model in trained.items():
        acc = model.score(X_test, y_test)
        rows.append({"Model": name, "Test Accuracy": round(acc, 4)})
    summary = pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False)
    print("\n" + summary.to_string(index=False))
    return summary


# ─────────────────────────────────────────────
# 6. PREDICT PERFORMANCE FOR ONE STUDENT
# ─────────────────────────────────────────────

def predict_performance(model, feature_vector: np.ndarray, label_encoder) -> str:
    """
    Predict performance label for a single student.
    feature_vector should already be scaled (StandardScaler applied).
    """
    pred = model.predict(feature_vector.reshape(1, -1))[0]
    return label_encoder.inverse_transform([pred])[0]


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    # Train without grid search for speed; set use_grid_search=True for tuning
    trained_models = train_models(X_train, y_train, use_grid_search=False)

    print("\n[RESULTS] Quick Test-Set Summary:")
    quick_summary(trained_models, X_test, y_test)

    print("\n[DONE] All models trained and saved.")