# Kargo Gönderisi Gecikme Riski – Web Arayüzü

Bu depo, "Makine Öğrenmesi ve Açıklanabilir Yapay Zekâ Yöntemleriyle Kargo Teslimat Gecikmelerinin Tahmini: Olist Veri Seti Üzerinde Karşılaştırmalı Bir Analiz" başlıklı dönem projesinin web arayüzünü içerir.

Arayüz, bir gönderinin sipariş anındaki (Aşama 1) ve kargoya teslim anındaki (Aşama 2) gecikme risk skorunu ve bu skora en çok katkıda bulunan değişkenleri SHAP değerleriyle gösterir.

**Araştırma prototipidir.** Modeller Olist veri setiyle (2016–2018) eğitilmiştir. Satıcı, güzergâh, alıcı eyaleti ve platform geçmişi ile yoğunluk bilgileri, not defterindeki tanımlarla ve yalnızca tahmin anından önceki siparişlerden hesaplanır (Aşama 1 için sipariş anı, Aşama 2 için kargoya teslim anı). Modeller Aralık 2017'ye kadarki siparişlerle eğitilip Ocak–Mart 2018 siparişleriyle seçildiği için sipariş tarihi yalnızca test dönemiyle (01.04.2018–31.07.2018) sınırlıdır. Böylece her tahmin, modelin görmediği bir dönem için yapılan bağımsız, ileriye dönük bir tahmindir. Uygulama canlı operasyon verisiyle çalışmaz. Gösterilen değer kalibre edilmiş bir olasılık değil, göreli bir model risk skorudur; farklı aşama ve modellerin skorları doğrudan karşılaştırılamaz. ORTA risk düzeyi (eşiğin yarısı ile eşik arası) yalnızca arayüzde kullanılan sezgisel bir ara banttır.

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## İçerik

- `app/streamlit_app.py`: arayüz
- `src/kargo/`: özellik hesaplama ve SHAP açıklama kodu
- `outputs/models/app_bundle.joblib`: eğitilmiş 8 model (2 aşama × 4 yöntem), geçmiş hesabı için sipariş ve teslimat zaman çizelgesi ve test döneminden örnek siparişler
- `outputs/models/arayuz_*.csv`: arayüz testlerinin sonuçları (10 000 siparişte not defteriyle sayısal hesaplama toleransı içinde eşleşme, 40 birim testi, 15 uçtan uca test)

## Veri kaynağı ve lisans

Modeller, Olist tarafından Kaggle'da yayımlanan "Brazilian E-Commerce Public Dataset by Olist" veri setiyle eğitilmiştir (<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>). Veri seti CC BY-NC-SA 4.0 lisansıyla paylaşılmaktadır. Bu depo yalnızca akademik ve ticari olmayan amaçlarla kullanılmalıdır. Depoda ham veri bulunmaz. Model paketindeki satıcı ve sipariş kimlikleri, veri setinde zaten anonimleştirilmiş olarak yayımlanan kimliklerdir.
