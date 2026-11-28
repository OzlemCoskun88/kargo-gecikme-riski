"""Özellik mühendisliği.

Temel ilke (veri sızıntısı kontrolü): Senaryo A'daki her özellik, siparişin
verildiği an (order_purchase_timestamp) itibarıyla BİLİNEBİLİR olmalıdır.

* Statik sipariş bilgileri (fiyat, kargo ücreti, ağırlık, kategori, eyaletler,
  mesafe, söz verilen süre) sipariş anında bilinir.
* Geçmişe dayalı oranlar (satıcının geçmiş gecikme oranı, güzergâhın geçmiş
  ortalama teslim süresi vb.) yalnızca sonucu sipariş anından ÖNCE kesinleşmiş
  (teslim tarihi < sipariş tarihi) siparişlerden hesaplanır. Bunun için
  pandas.merge_asof ile "o ana kadar bilinen" kümülatif istatistikler alınır.
* Senaryo B (araştırma sorusu 4) ek olarak kargoya teslim sonrasında
  oluşan bilgileri içerir; yalnızca karşılaştırma amaçlıdır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SMOOTHING

PURCHASE = "order_purchase_timestamp"
DELIVERED = "order_delivered_customer_date"

# Brezilya e-ticaretinde talebi etkileyen başlıca dönemler (veri aralığı 2016-2018)
PEAK_DATES = pd.to_datetime([
    "2016-11-25", "2016-12-25", "2017-02-28", "2017-05-14", "2017-11-24",
    "2017-12-25", "2018-02-13", "2018-05-13", "2018-11-23", "2018-12-25",
])  # Black Friday, Noel, Karnaval, Anneler Günü


HANDOVER = "handover_time"  # Aşama 2 tahmin anı: kargoya teslim anı


def _asof_stats(df: pd.DataFrame, key: str | None, prefix: str, asof: str = PURCHASE) -> pd.DataFrame:
    """Her sipariş için, tahmin anından (asof) önce sonuçlanmış siparişlerin
    kümülatif gecikme ve teslim süresi istatistikleri (key=None -> tüm platform)."""
    by = [key] if key else []
    ev = df[by + [DELIVERED, "is_late", "actual_delivery_days"]].sort_values(DELIVERED).copy()
    g = ev.groupby(key) if key else ev
    ev[f"{prefix}_n"] = (g.cumcount() + 1) if key else np.arange(1, len(ev) + 1)
    ev[f"{prefix}_late_sum"] = g["is_late"].cumsum()
    ev[f"{prefix}_days_sum"] = g["actual_delivery_days"].cumsum()
    ev = ev.drop(columns=["is_late", "actual_delivery_days"])

    left = df[by + [asof]].reset_index().sort_values(asof)
    out = pd.merge_asof(
        left, ev, left_on=asof, right_on=DELIVERED, by=key,
        direction="backward", allow_exact_matches=False,
    )
    out = out.set_index("index").sort_index()
    cols = [f"{prefix}_n", f"{prefix}_late_sum", f"{prefix}_days_sum"]
    return out[cols].fillna(0)


def add_history_features(df: pd.DataFrame, asof: str = PURCHASE, suffix: str = "",
                         m: float = SMOOTHING) -> pd.DataFrame:
    """Geçmiş performans özellikleri. asof=PURCHASE -> Aşama 1 (sipariş anı),
    asof=HANDOVER, suffix="_h" -> Aşama 2 (kargoya teslim anı) sürümleri."""
    df = df.copy()
    glob = _asof_stats(df, None, "glob", asof)
    glob_rate = (glob.glob_late_sum / glob.glob_n.replace(0, np.nan)).fillna(0.08)
    glob_days = (glob.glob_days_sum / glob.glob_n.replace(0, np.nan)).fillna(12.0)

    for key, prefix in [("seller_id", "seller"), ("route", "route"), ("customer_state", "cstate")]:
        s = _asof_stats(df, key, prefix, asof)
        n = s[f"{prefix}_n"]
        # Bayes yumuşatma: az gözlemli satıcı/güzergâhlar platform ortalamasına çekilir
        df[f"{prefix}_hist_late_rate{suffix}"] = (s[f"{prefix}_late_sum"] + m * glob_rate) / (n + m)
        df[f"{prefix}_hist_avg_days{suffix}"] = (s[f"{prefix}_days_sum"] + m * glob_days) / (n + m)
        df[f"{prefix}_hist_n{suffix}"] = n
    df[f"glob_hist_late_rate{suffix}"] = glob_rate
    if suffix:
        return df

    return df


def add_volume_features(df: pd.DataFrame, all_orders: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hacim ve yoğunluk özellikleri: son 7 günde platformdaki sipariş sayısı, satıcının son 30
    gündeki sipariş sayısı, satıcının önceki sipariş sayısı ve platformdaki yaşı.

    Bu sayımlar TÜM siparişlerden (iptal edilen, teslim edilmeyen siparişler dâhil) yapılır.
    Sipariş anında bir siparişin ileride teslim edilip edilmeyeceği bilinemeyeceği için yalnızca
    teslim edilmiş siparişlerden saymak, geleceğe bağlı bir seçim yapmak olurdu.
    Yalnızca tahmin anından ÖNCE verilmiş siparişler sayılır (aynı an hariç).
    all_orders verilmezse (ör. sentetik deneme) df'nin kendisi kullanılır.
    """
    df = df.copy()
    src = (all_orders if all_orders is not None else df)[[PURCHASE, "seller_id"]].dropna(subset=[PURCHASE])
    t_all = np.sort(src[PURCHASE].values)
    t = df[PURCHASE].values
    df["platform_orders_7d"] = (np.searchsorted(t_all, t, side="left")
                                - np.searchsorted(t_all, t - np.timedelta64(7, "D"), side="left")).astype(float)
    prev = np.zeros(len(df)); last30 = np.zeros(len(df)); age = np.zeros(len(df))
    groups = {k: np.sort(g.values) for k, g in src.dropna(subset=["seller_id"]).groupby("seller_id")[PURCHASE]}
    for k, idx in df.groupby("seller_id").indices.items():
        ts = groups.get(k)
        tt = t[idx]
        if ts is None:
            continue
        prev[idx] = np.searchsorted(ts, tt, side="left")
        last30[idx] = prev[idx] - np.searchsorted(ts, tt - np.timedelta64(30, "D"), side="left")
        age[idx] = np.maximum((tt - ts[0]) / np.timedelta64(1, "D"), 0)
    df["seller_prev_orders"] = prev
    df["seller_orders_30d"] = last30
    df["seller_age_days"] = age
    return df


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    p = df[PURCHASE]
    df["promised_days"] = (df.order_estimated_delivery_date - p).dt.total_seconds() / 86400
    df["shipping_limit_days"] = (df.shipping_limit_date - p).dt.total_seconds() / 86400
    df["purchase_month"] = p.dt.month
    df["purchase_dow"] = p.dt.dayofweek
    df["purchase_hour"] = p.dt.hour
    df["is_weekend"] = (df.purchase_dow >= 5).astype(int)
    # Bir sonraki yoğun döneme kalan gün
    nxt = np.searchsorted(PEAK_DATES.values, p.values)
    nxt = np.clip(nxt, 0, len(PEAK_DATES) - 1)
    df["days_to_peak"] = (PEAK_DATES.values[nxt] - p.values) / np.timedelta64(1, "D")
    df["is_peak_season"] = ((p.dt.month == 11) & (p.dt.day >= 15) | (p.dt.month == 12)).astype(int)
    df["same_state"] = (df.customer_state == df.seller_state).astype(int)
    df["freight_ratio"] = df.total_freight / df.total_price.replace(0, np.nan)
    df["log_distance"] = np.log1p(df.distance_km)
    return df


def add_post_handover_features(df: pd.DataFrame) -> pd.DataFrame:
    """Senaryo B: kargoya teslim sonrası bilinen bilgiler (araştırma sorusu 4)."""
    df = df.copy()
    p = df[PURCHASE]
    # Onay kargoya teslimden sonra kaydedilmişse (ya da eksikse) bu bilgi kargoya teslim anında
    # bilinmez: onay süresi eksik değer olarak bırakılır (kırpma/düzeltme yapılmaz).
    known = df.order_approved_at.notna() & (df.order_approved_at <= df.order_delivered_carrier_date)
    df["approval_hours"] = ((df.order_approved_at - p).dt.total_seconds() / 3600).where(known)
    # Kronolojik filtre (data.chronology_filter) sonrası kargoya teslim sipariş anından önce olamaz
    df["handover_days"] = (df.order_delivered_carrier_date - p).dt.total_seconds() / 86400
    df["handover_late"] = (df.order_delivered_carrier_date > df.shipping_limit_date).astype(int)
    df["remaining_days_at_handover"] = (
        (df.order_estimated_delivery_date - df.order_delivered_carrier_date).dt.total_seconds() / 86400
    )
    return df


def build_features(df: pd.DataFrame, all_orders: pd.DataFrame | None = None) -> pd.DataFrame:
    df = add_static_features(df)
    df = add_history_features(df)
    df = add_volume_features(df, all_orders)
    df = add_post_handover_features(df)
    # Aşama 2'nin tahmin anı: kargoya teslim anı (kronolojik filtre sonrası sipariş anından önce olamaz)
    df[HANDOVER] = df["order_delivered_carrier_date"]
    df = add_history_features(df, asof=HANDOVER, suffix="_h")
    return df


CAT_FEATURES = ["customer_state", "seller_state", "main_category", "payment_type"]

NUM_FEATURES_A = [
    # sipariş / ürün
    "n_items", "n_sellers", "total_price", "total_freight", "freight_ratio",
    "total_weight_g", "max_weight_g", "total_volume_cm3", "mean_photos",
    "payment_value", "payment_installments",
    # coğrafya
    "distance_km", "log_distance", "same_state",
    # söz verilen süreler
    "promised_days", "shipping_limit_days",
    # zaman / dönemsel yoğunluk
    "purchase_month", "purchase_dow", "purchase_hour", "is_weekend",
    "days_to_peak", "is_peak_season", "platform_orders_7d", "seller_orders_30d",
    # geçmiş performans (sızıntısız)
    "seller_hist_late_rate", "seller_hist_avg_days", "seller_hist_n",
    "route_hist_late_rate", "route_hist_avg_days", "route_hist_n",
    "cstate_hist_late_rate", "cstate_hist_avg_days", "glob_hist_late_rate",
    "seller_prev_orders", "seller_age_days",
]

HIST_FEATURES = [
    "seller_hist_late_rate", "seller_hist_avg_days", "seller_hist_n",
    "route_hist_late_rate", "route_hist_avg_days", "route_hist_n",
    "cstate_hist_late_rate", "cstate_hist_avg_days", "glob_hist_late_rate",
]
POST_FEATURES = ["approval_hours", "handover_days", "handover_late", "remaining_days_at_handover"]
# Aşama 2: geçmiş performans özellikleri kargoya teslim anı itibarıyla yeniden hesaplanır
NUM_FEATURES_B = (
    [f for f in NUM_FEATURES_A if f not in HIST_FEATURES]
    + [f + "_h" for f in HIST_FEATURES]
    + POST_FEATURES
)

TARGET = "is_late"
