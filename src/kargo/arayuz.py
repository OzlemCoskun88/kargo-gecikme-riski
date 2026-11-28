"""Web arayüzünün hesaplama kısmı (Streamlit'ten bağımsız, test edilebilir).

Arayüzde girilen sipariş bilgilerinden, model eğitiminde kullanılan özellik
satırlarını (Aşama 1 ve Aşama 2) üretir; risk skorunu, risk düzeyini ve
SHAP katkılarını hesaplar.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import shap

from .data import haversine_km
from .explain import explain_frame, group_onehot
from .features import CAT_FEATURES, PEAK_DATES

ASAMALAR = ("Aşama 1", "Aşama 2")
ASAMA_AD = {"Aşama 1": "Sipariş anı", "Aşama 2": "Kargoya teslim anı"}
MODEL_AD = {"LogisticRegression": "Lojistik Regresyon", "RandomForest": "Random Forest",
            "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
STRATEJI_AD = {"weighted": "sınıf ağırlıklı", "undersample": "alt örnekleme", "none": "dengeleme yok"}
NEW_SELLER = "(yeni satıcı)"

FEATURE_TR = {
    "seller_hist_late_rate": "Satıcının geçmiş gecikme oranı",
    "seller_hist_avg_days": "Satıcının geçmiş ort. teslim süresi",
    "route_hist_late_rate": "Güzergâhın geçmiş gecikme oranı",
    "route_hist_avg_days": "Güzergâhın geçmiş ort. teslim süresi",
    "cstate_hist_late_rate": "Alıcı eyaletinin geçmiş gecikme oranı",
    "cstate_hist_avg_days": "Alıcı eyaletinin geçmiş ort. teslim süresi",
    "promised_days": "Söz verilen teslim süresi (gün)",
    "shipping_limit_days": "Kargoya verme süresi (gün)",
    "distance_km": "Satıcı–alıcı mesafesi (km)", "log_distance": "Mesafe (log)",
    "platform_orders_7d": "Son 7 gün platform yoğunluğu",
    "seller_orders_30d": "Satıcının son 30 gün sipariş sayısı",
    "customer_state": "Alıcı eyaleti", "seller_state": "Satıcı eyaleti",
    "main_category": "Ürün kategorisi", "payment_type": "Ödeme tipi",
    "total_freight": "Kargo ücreti", "total_price": "Ürün tutarı",
    "freight_ratio": "Kargo / ürün tutarı oranı", "total_weight_g": "Toplam ağırlık (g)",
    "max_weight_g": "En ağır ürün (g)", "mean_photos": "Ürün fotoğraf sayısı",
    "days_to_peak": "Yoğun döneme kalan gün", "is_peak_season": "Yoğun sezon",
    "purchase_month": "Sipariş ayı", "purchase_dow": "Haftanın günü",
    "same_state": "Aynı eyalet", "seller_prev_orders": "Satıcının önceki sipariş sayısı",
    "seller_age_days": "Satıcının platform yaşı (gün)",
    "seller_hist_n": "Satıcının geçmiş teslimat sayısı",
    "route_hist_n": "Güzergâhın geçmiş teslimat sayısı",
    "glob_hist_late_rate": "Platform geneli gecikme oranı",
    "purchase_hour": "Sipariş saati", "is_weekend": "Hafta sonu",
    "n_items": "Ürün adedi", "n_sellers": "Satıcı sayısı", "total_volume_cm3": "Toplam hacim",
    "payment_installments": "Taksit sayısı", "payment_value": "Ödeme tutarı",
    "approval_hours": "Ödeme onay süresi (saat)",
    "handover_days": "Kargoya teslim süresi (gün)",
    "handover_late": "Kargoya geç teslim",
    "remaining_days_at_handover": "Teslimde söz verilen tarihe kalan gün",
}


def tr(col: str) -> str:
    """Değişkenin Türkçe adı; Aşama 2 geçmiş değişkenleri (_h) aynı adla gösterilir."""
    base = col[:-2] if col.endswith("_h") else col
    return FEATURE_TR.get(base, base)


GLOB = tr("glob_hist_late_rate")


@dataclass
class Siparis:
    seller_id: str
    seller_state: str
    customer_state: str
    ts: datetime
    promised_days: float
    shipping_limit_days: float
    category: str
    payment_type: str
    installments: int
    n_items: int
    price: float
    freight: float
    weight_g: float
    volume_cm3: float
    distance_km: float
    platform_orders_7d: float
    seller_orders_30d: float
    # Aşama 2 (kargoya teslim anı) bilgileri
    approval_hours: float = np.nan
    handover_ts: datetime | None = None


def zip_distance(L: dict, seller_id: str, seller_zip: int, cust_zip: int) -> float | None:
    """Posta kodu öneklerinden satıcı–alıcı mesafesi; bulunamazsa None."""
    cent = L["centroids"]
    if seller_id != NEW_SELLER:
        seller_zip = L["seller"].loc[seller_id, "seller_zip_code_prefix"]
    if not cust_zip or pd.isna(seller_zip) or cust_zip not in cent.index or int(seller_zip) not in cent.index:
        return None
    a, b = cent.loc[cust_zip], cent.loc[int(seller_zip)]
    return float(haversine_km(a.lat, a.lng, b.lat, b.lng))


def _hist(L, table, key, prefix):
    if key in table.index and pd.notna(table.loc[key, "hist_n"]):
        r = table.loc[key]
        return {f"{prefix}_hist_late_rate": r.hist_late_rate,
                f"{prefix}_hist_avg_days": r.hist_avg_days, f"{prefix}_hist_n": r.hist_n}
    # Geçmişi olmayan satıcı/güzergâh: eğitimdeki Bayes yumuşatmasında n=0 -> platform ortalaması
    return {f"{prefix}_hist_late_rate": L["glob_rate"], f"{prefix}_hist_avg_days": L["glob_days"],
            f"{prefix}_hist_n": 0}


def build_frame(L: dict, s: Siparis) -> pd.DataFrame:
    """Her iki aşamanın da kullandığı tüm sütunları içeren tek satırlık tablo.

    Geçmiş performans değerleri arayüzde tek bir tarih (veri setinin sonu) itibarıyla
    okunduğundan, Aşama 2'nin _h sürümleri Aşama 1 değerleriyle aynıdır.
    """
    med = L["medians"]
    known = s.seller_id != NEW_SELLER
    srow = L["seller"].loc[s.seller_id] if known else None
    t = pd.Timestamp(s.ts)
    nxt = PEAK_DATES[PEAK_DATES >= t]
    row = {
        "n_items": s.n_items, "n_sellers": 1, "total_price": s.price, "total_freight": s.freight,
        "freight_ratio": s.freight / s.price if s.price else np.nan, "total_weight_g": s.weight_g,
        "max_weight_g": s.weight_g, "total_volume_cm3": s.volume_cm3, "mean_photos": med.mean_photos,
        "payment_value": s.price + s.freight, "payment_installments": s.installments,
        "distance_km": s.distance_km, "log_distance": np.log1p(s.distance_km),
        "same_state": int(s.customer_state == s.seller_state),
        "promised_days": s.promised_days, "shipping_limit_days": s.shipping_limit_days,
        "purchase_month": t.month, "purchase_dow": t.weekday(), "purchase_hour": t.hour,
        "is_weekend": int(t.weekday() >= 5),
        "days_to_peak": (nxt[0] - t).days if len(nxt) else 365,
        "is_peak_season": int((t.month == 11 and t.day >= 15) or t.month == 12),
        "platform_orders_7d": s.platform_orders_7d, "seller_orders_30d": s.seller_orders_30d,
        "glob_hist_late_rate": L["glob_rate"],
        "seller_prev_orders": srow.seller_prev_orders if known else 0,
        "seller_age_days": max((t - srow.first_order).days, 0) if known and pd.notna(srow.first_order) else 0,
        "customer_state": s.customer_state, "seller_state": s.seller_state,
        "main_category": s.category, "payment_type": s.payment_type,
    }
    row |= _hist(L, L["seller"], s.seller_id, "seller")
    row |= _hist(L, L["route"], f"{s.seller_state}->{s.customer_state}", "route")
    row |= _hist(L, L["cstate"], s.customer_state, "cstate")
    for k in [k for k in row if "_hist_" in k]:
        row[k + "_h"] = row[k]
    if s.handover_ts is not None:
        hd = max((pd.Timestamp(s.handover_ts) - t).total_seconds() / 86400, 0)
        row |= {"approval_hours": s.approval_hours, "handover_days": hd,
                "handover_late": int(hd > s.shipping_limit_days),
                "remaining_days_at_handover": s.promised_days - hd}
    return pd.DataFrame([row])


def risk_level(p: float, thr: float) -> str:
    """Eşik ve üstü YÜKSEK, eşiğin yarısı ile eşik arası ORTA, altı DÜŞÜK."""
    return "YÜKSEK" if p >= thr else ("ORTA" if p >= thr / 2 else "DÜŞÜK")


ONERI = {
    "YÜKSEK": "Gönderiyi öncelikli izleme listesine almak ve alıcıyı olası gecikme konusunda önceden bilgilendirmek değerlendirilebilir.",
    "ORTA": "Gönderi izlemeye alınabilir; bir sonraki aşamada (kargoya teslimde) risk yeniden değerlendirilmelidir.",
    "DÜŞÜK": "Standart süreç yeterli görünmektedir.",
}


def shap_scale(model: str) -> str:
    return "olasılık" if model == "RandomForest" else "log-odds"


def _fmt(col: str, v) -> str:
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return "–"
    if "late_rate" in col:
        return f"%{100 * v:.1f}".replace(".", ",")
    if col in {"same_state", "is_weekend", "is_peak_season", "handover_late"}:
        return "evet" if v else "hayır"
    if float(v).is_integer() or abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.1f}".replace(".", ",")


def explain(pipe, X: pd.DataFrame, background: pd.DataFrame | None = None) -> shap.Explanation:
    """Ağaç modelleri için TreeExplainer, Lojistik Regresyon için LinearExplainer."""
    if type(pipe.named_steps["clf"]).__name__ == "LogisticRegression":
        prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
        names = prep.get_feature_names_out()
        bg = pd.DataFrame(prep.transform(background), columns=names)
        ex = shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg)))
        return ex(pd.DataFrame(prep.transform(X), columns=names, index=X.index))
    return explain_frame(pipe, X)


def predict_explain(bundle: dict, asama: str, model: str, frame: pd.DataFrame, k: int = 8):
    """(risk skoru, eşik, en büyük k SHAP katkısı tablosu)."""
    pipe, cols, thr = bundle["models"][(asama, model)]
    X = frame[cols]
    p = float(pipe.predict_proba(X)[:, 1][0])
    ex = explain(pipe, X, bundle["background"].get(asama))
    s = group_onehot(pd.Series(ex[0].values, index=ex[0].feature_names), CAT_FEATURES)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:k]
    r = pd.DataFrame({"değişken": [tr(c) for c in s.index],
                      "değer": [_fmt(c, X.iloc[0][c]) if c in X else "" for c in s.index],
                      "katkı": s.values})
    return p, float(thr), r
