# Kargo Gönderisi Gecikme Riski – Web Arayüzü

Bu depo, "Makine Öğrenmesi ve Açıklanabilir Yapay Zekâ Yöntemleriyle Kargo Teslimat Gecikmelerinin Tahmini: Olist Veri Seti Üzerinde Karşılaştırmalı Bir Analiz" başlıklı dönem projesinin web arayüzünü içerir.

Arayüz, bir gönderinin sipariş anındaki (Aşama 1) ve kargoya teslim anındaki (Aşama 2) gecikme risk skorunu ve bu skora en çok katkıda bulunan değişkenleri SHAP değerleriyle gösterir.

**Araştırma prototipidir.** Modeller Olist veri setiyle (2016–2018) eğitilmiştir. Satıcı, güzergâh ve eyalet geçmiş performansları 01.08.2018 itibarıyla hesaplanmıştır. Uygulama canlı operasyon verisiyle çalışmaz. Gösterilen değer kalibre edilmiş bir olasılık değil, göreli bir model risk skorudur.

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## İçerik

- `app/streamlit_app.py`: arayüz
- `src/kargo/`: özellik hesaplama ve SHAP açıklama kodu
- `outputs/models/app_bundle.joblib`: eğitilmiş 8 model (2 aşama × 4 yöntem), geçmiş performans tabloları ve test döneminden örnek siparişler

## Veri kaynağı ve lisans

Modeller, Olist tarafından Kaggle'da yayımlanan "Brazilian E-Commerce Public Dataset by Olist" veri setiyle eğitilmiştir (<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>). Veri seti CC BY-NC-SA 4.0 lisansıyla paylaşılmaktadır. Bu depo yalnızca akademik ve ticari olmayan amaçlarla kullanılmalıdır. Depoda ham veri bulunmaz. Model paketindeki satıcı ve sipariş kimlikleri, veri setinde zaten anonimleştirilmiş olarak yayımlanan kimliklerdir.
