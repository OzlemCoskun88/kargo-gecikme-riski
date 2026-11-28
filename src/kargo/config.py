"""Proje genelinde kullanılan yollar ve sabitler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# KARGO_HOME ortam değişkeni verilirse veri ve çıktılar oraya yazılır
# (ör. sentetik veriyle deneme yaparken gerçek çıktıların üzerine yazmamak için).
WORK = Path(os.environ.get("KARGO_HOME", ROOT))
RAW_DIR = WORK / "data" / "raw"
PROCESSED_DIR = WORK / "data" / "processed"
OUTPUT_DIR = WORK / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
FIG_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

# Kaggle'dan indirilen dosya adları (olistbr/brazilian-ecommerce)
FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}
# NOT: olist_order_reviews_dataset.csv bilinçli olarak kullanılmıyor;
# yorumlar teslimattan SONRA yazılır, hedefi doğrudan sızdırır.

# Zamana dayalı ayrım sınırları (sipariş tarihine göre)
TRAIN_END = "2018-01-01"   # eğitim: < 2018-01-01
VALID_END = "2018-04-01"   # doğrulama: [2018-01-01, 2018-04-01)
TEST_END = "2018-08-01"    # test: [2018-04-01, 2018-08-01)
# 2018-08 sonrası siparişler veri anlık görüntüsünde henüz teslim edilmemiş
# olabileceğinden (sağdan sansürleme) analiz dışı bırakılır.

RANDOM_STATE = 42

# Geçmiş istatistikler için Bayes yumuşatma gücü (sanal gözlem sayısı)
SMOOTHING = 20
