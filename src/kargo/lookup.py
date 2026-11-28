"""Web arayüzü için 'güncel durum' tabloları.

Arayüzde yeni bir sipariş girildiğinde satıcının ve güzergâhın geçmiş
performansı, veri setindeki son tarihe kadar sonuçlanmış siparişlerden okunur.
"""
from __future__ import annotations

import pandas as pd

from .config import SMOOTHING


def build_lookups(df: pd.DataFrame, as_of: str, centroids: pd.DataFrame,
                  m: float = SMOOTHING, all_orders: pd.DataFrame | None = None) -> dict:
    hist = df[df.order_delivered_customer_date < as_of]
    glob_rate = hist.is_late.mean()
    glob_days = hist.actual_delivery_days.mean()

    def stats(key):
        g = hist.groupby(key).agg(n=("is_late", "size"), late=("is_late", "sum"),
                                  days=("actual_delivery_days", "sum"))
        return pd.DataFrame({
            "hist_late_rate": (g.late + m * glob_rate) / (g.n + m),
            "hist_avg_days": (g.days + m * glob_days) / (g.n + m),
            "hist_n": g.n,
        })

    recent = df[df.order_purchase_timestamp < as_of]
    seller_info = recent.groupby("seller_id").agg(
        seller_state=("seller_state", "last"),
        seller_zip_code_prefix=("seller_zip_code_prefix", "last"),
        seller_prev_orders=("order_id", "size"),
        first_order=("order_purchase_timestamp", "min"),
    )
    if all_orders is not None:  # hacim sayımları tüm siparişlerden (teslim edilmeyenler dâhil)
        a = all_orders[all_orders.order_purchase_timestamp < as_of].groupby("seller_id").agg(
            seller_prev_orders=("order_id", "size"), first_order=("order_purchase_timestamp", "min"))
        seller_info = seller_info.drop(columns=["seller_prev_orders", "first_order"]).join(a, how="outer")
    return {
        "as_of": as_of,
        "glob_rate": glob_rate,
        "glob_days": glob_days,
        "seller": stats("seller_id").join(seller_info, how="outer"),
        "route": stats("route"),
        "cstate": stats("customer_state"),
        "centroids": centroids,
        "medians": df.median(numeric_only=True),
        "categories": sorted(df.main_category.dropna().unique()),
        "states": sorted(set(df.customer_state.dropna()) | set(df.seller_state.dropna())),
        "payment_types": sorted(df.payment_type.dropna().unique()),
    }
