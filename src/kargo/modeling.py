"""Model tanımları, zamana dayalı ayrım ve değerlendirme yardımcıları."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE, TEST_END, TRAIN_END, VALID_END
from .features import CAT_FEATURES, PURCHASE, TARGET


def time_split(df: pd.DataFrame, label_known: bool = True):
    """Sipariş tarihine göre eğitim / doğrulama / test ayrımı.

    label_known=True: bir dönemin sonunda henüz teslim edilmemiş (etiketi bilinmeyen)
    siparişler o dönemin eğitim/doğrulama kümesinden çıkarılır. Böylece model, gerçek
    kullanımda o tarihte sahip olunamayacak etiketlerle eğitilmez.
    """
    p, d = df[PURCHASE], df["order_delivered_customer_date"]
    train = df[(p < TRAIN_END) & ((not label_known) | (d < TRAIN_END))]
    valid = df[(p >= TRAIN_END) & (p < VALID_END) & ((not label_known) | (d < VALID_END))]
    test = df[(p >= VALID_END) & (p < TEST_END)]
    return train, valid, test


def make_preprocessor(num_features: list[str], scale: bool, cat_features: list[str] | None = None) -> ColumnTransformer:
    cat_features = CAT_FEATURES if cat_features is None else cat_features
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num_features), ("cat", cat, cat_features)],
        verbose_feature_names_out=False,
    )


def make_models(pos_weight: float, imbalance: str = "weighted") -> dict:
    """imbalance: 'weighted' -> sınıf ağırlıklandırma, 'none' -> ağırlıksız.
    ('undersample' seçeneği eğitim verisi üzerinde train.py içinde uygulanır.)"""
    w = imbalance == "weighted"
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, C=0.5, class_weight="balanced" if w else None),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
            class_weight="balanced_subsample" if w else None, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, eval_metric="auc", n_jobs=-1,
            scale_pos_weight=pos_weight if w else 1.0, random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbose=-1,
            scale_pos_weight=pos_weight if w else 1.0, random_state=RANDOM_STATE),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Doğrulama kümesinde F1'i en büyükleyen karar eşiği."""
    grid = np.linspace(0.01, 0.99, 99)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "threshold": threshold,
        "positive_rate": float(np.mean(y_true)),
    }


def undersample(X: pd.DataFrame, y: pd.Series, ratio: float = 1.0, seed: int = RANDOM_STATE):
    """Çoğunluk sınıfını rastgele azaltır (ratio = negatif/pozitif)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    keep = rng.choice(neg, size=min(len(neg), int(len(pos) * ratio)), replace=False)
    idx = np.sort(np.concatenate([pos, keep]))
    return X.iloc[idx], y.iloc[idx]


__all__ = ["time_split", "make_preprocessor", "make_models", "best_f1_threshold",
           "evaluate", "undersample", "TARGET"]
