"""Ham Olist tablolarını okuma ve sipariş düzeyinde tek tabloya birleştirme.

Analiz birimi: sipariş (order_id). Bir siparişte birden fazla ürün/satıcı
olabildiği için kalem (item) düzeyindeki bilgiler sipariş düzeyine toplanır;
satıcıya ait özellikler için siparişteki "ana satıcı" (en yüksek tutarlı
kalemin satıcısı) kullanılır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FILES, RAW_DIR

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_raw(raw_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    missing = [f for f in FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{raw_dir} klasöründe eksik dosyalar: {missing}\n"
            "Veri setini https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
            "adresinden indirip CSV dosyalarını bu klasöre çıkarın."
        )
    t = {k: pd.read_csv(raw_dir / f) for k, f in FILES.items()}
    for c in DATE_COLS:
        t["orders"][c] = pd.to_datetime(t["orders"][c])
    t["items"]["shipping_limit_date"] = pd.to_datetime(t["items"]["shipping_limit_date"])
    return t


def zip_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """Posta kodu öneki başına medyan koordinat (Brezilya sınırları dışındaki hatalı noktalar atılır)."""
    g = geo[
        geo.geolocation_lat.between(-34, 6) & geo.geolocation_lng.between(-74, -34)
    ]
    return (
        g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .median()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def all_orders_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Durumundan bağımsız TÜM siparişler: sipariş anı ve ana satıcı (hacim/yoğunluk sayımları için)."""
    main = (t["items"].sort_values("price", ascending=False).drop_duplicates("order_id")
            .set_index("order_id")[["seller_id"]])
    return t["orders"][["order_id", "order_purchase_timestamp", "order_status"]].merge(
        main, left_on="order_id", right_index=True, how="left")


def chronology_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Kronolojik tutarlılık: sipariş <= kargoya teslim <= müşteriye teslim olmalıdır.

    Bu sıralamayı bozan siparişler analizden çıkarılır (sayıları döndürülür). Ödeme onayının
    kargoya teslimden SONRA kaydedildiği siparişler çıkarılmaz; bu siparişlerde onay bilgisi
    kargoya teslim anında bilinmediği için onay süresi eksik değer olarak işlenir
    (bkz. features.add_post_handover_features).
    """
    P, A, C, D = ("order_purchase_timestamp", "order_approved_at",
                  "order_delivered_carrier_date", "order_delivered_customer_date")
    c_before_p = df[C] < df[P]
    d_before_c = df[D] < df[C]
    bad = c_before_p | d_before_c
    rep = {"baslangic": int(len(df)), "kargo_siparisten_once": int(c_before_p.sum()),
           "musteri_kargodan_once": int(d_before_c.sum()), "cikarilan": int(bad.sum()),
           "kalan": int((~bad).sum()), "onay_eksik": int(df[A].isna().sum()),
           "onay_kargodan_sonra": int((df[A] > df[C])[~bad].sum()),
           "onay_siparisten_once": int((df[A] < df[P]).sum())}
    return df[~bad].reset_index(drop=True), rep


def build_order_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = t["orders"]
    # Yalnızca teslim edilmiş ve teslim tarihi bilinen siparişler (hedef tanımlanabilir olanlar)
    orders = orders[
        (orders.order_status == "delivered")
        & orders.order_delivered_customer_date.notna()
        & orders.order_estimated_delivery_date.notna()
        & orders.order_delivered_carrier_date.notna()  # Aşama 2 için kargoya teslim anı gerekli
    ].copy()

    # --- Kalem düzeyi -> sipariş düzeyi ---
    items = t["items"].merge(t["products"], on="product_id", how="left")
    items = items.merge(t["category_translation"], on="product_category_name", how="left")
    items["volume_cm3"] = items.product_length_cm * items.product_height_cm * items.product_width_cm

    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        max_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("volume_cm3", "sum"),
        mean_photos=("product_photos_qty", "mean"),
        shipping_limit_date=("shipping_limit_date", "max"),
    )
    # Ana satıcı ve ana kategori: en yüksek fiyatlı kalem
    main = items.sort_values("price", ascending=False).drop_duplicates("order_id")
    main = main.set_index("order_id")[["seller_id", "product_category_name_english"]].rename(
        columns={"product_category_name_english": "main_category"}
    )
    agg = agg.join(main)

    pay = t["payments"].groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        n_payment_methods=("payment_type", "nunique"),
    )
    main_pay = (
        t["payments"].sort_values("payment_value", ascending=False)
        .drop_duplicates("order_id").set_index("order_id")[["payment_type"]]
    )
    pay = pay.join(main_pay)

    df = orders.merge(agg, left_on="order_id", right_index=True, how="inner")
    df = df.merge(pay, left_on="order_id", right_index=True, how="left")
    df = df.merge(t["customers"], on="customer_id", how="left")
    df = df.merge(t["sellers"], on="seller_id", how="left")

    # --- Coğrafya ve mesafe ---
    cent = zip_centroids(t["geolocation"])
    df = df.merge(cent.add_prefix("cust_"), left_on="customer_zip_code_prefix", right_index=True, how="left")
    df = df.merge(cent.add_prefix("sell_"), left_on="seller_zip_code_prefix", right_index=True, how="left")
    df["distance_km"] = haversine_km(df.cust_lat, df.cust_lng, df.sell_lat, df.sell_lng)

    # --- Hedef değişken ---
    # Gecikme: müşteriye teslim TARİHİ, tahmini teslim TARİHİNDEN sonra ise 1.
    # (Tahmini tarih gün düzeyinde verildiği için gün düzeyinde karşılaştırılır.)
    df["is_late"] = (
        df.order_delivered_customer_date.dt.normalize() > df.order_estimated_delivery_date.dt.normalize()
    ).astype(int)
    df["delay_days"] = (
        df.order_delivered_customer_date.dt.normalize() - df.order_estimated_delivery_date.dt.normalize()
    ).dt.days
    df["actual_delivery_days"] = (
        df.order_delivered_customer_date - df.order_purchase_timestamp
    ).dt.total_seconds() / 86400

    df["route"] = df.seller_state.astype(str) + "->" + df.customer_state.astype(str)
    return df.sort_values("order_purchase_timestamp").reset_index(drop=True)
