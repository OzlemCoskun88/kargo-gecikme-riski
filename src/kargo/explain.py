"""SHAP yardımcıları (hem analiz betiği hem web arayüzü kullanır)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def explain_frame(pipe, X: pd.DataFrame) -> shap.Explanation:
    """Pipeline'daki ağaç modeli için, ön işlenmiş özellik uzayında SHAP değerleri.

    Ölçek modele göre değişir: RandomForest için olasılık, XGBoost/LightGBM için log-odds.
    """
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    ex = shap.TreeExplainer(clf)
    sv = ex(Xt)
    if sv.values.ndim == 3:  # RandomForest: (n, özellik, sınıf) -> pozitif sınıf
        sv = sv[:, :, 1]
    return sv


def group_onehot(values: pd.Series, cat_features: list[str]) -> pd.Series:
    """one-hot sütunlarının (ör. customer_state_SP) değerlerini ana değişkende toplar."""
    def base(name):
        for c in cat_features:
            if name == c or name.startswith(c + "_"):
                return c
        return name
    return values.groupby(values.index.map(base)).sum()


def top_reasons(expl_row: shap.Explanation, cat_features: list[str], k: int = 6) -> pd.DataFrame:
    s = group_onehot(pd.Series(expl_row.values, index=expl_row.feature_names), cat_features)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:k]
    return pd.DataFrame({"değişken": s.index, "katkı": s.values,
                         "yön": np.where(s.values > 0, "riski artırıyor", "riski azaltıyor")})


def group_onehot_matrix(values: np.ndarray, names, cat_features: list[str]) -> pd.DataFrame:
    """Sipariş düzeyinde birleştirme: her siparişte bir kategorik değişkenin one-hot sütunlarına ait
    İŞARETLİ SHAP değerleri toplanır (yerel açıklamayla aynı tanım). Küresel önem bu tablonun
    mutlak değerlerinin ortalamasıdır: group_onehot_matrix(...).abs().mean()."""
    frame = pd.DataFrame(values, columns=list(names))
    def base(name):
        for c in cat_features:
            if name == c or name.startswith(c + "_"):
                return c
        return name
    return frame.T.groupby(frame.columns.map(base)).sum().T
