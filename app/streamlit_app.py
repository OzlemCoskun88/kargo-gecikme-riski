"""Kargo gönderisi teslimat gecikmesi risk tahmini: web arayüzü (araştırma prototipi).

Çalıştırma (proje kök klasöründen):  streamlit run app/streamlit_app.py
Gerekli dosya: outputs/models/app_bundle.joblib  (scripts/06_arayuz_modeli.py üretir)
"""
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from kargo.arayuz import (ASAMA_AD, ASAMALAR, GLOB, MODEL_AD, NEW_SELLER, ONERI, STRATEJI_AD,  # noqa: E402
                          Siparis, build_frame, check_inputs, predict_explain, risk_level, shap_scale, tr, zip_distance)
from kargo.config import MODEL_DIR  # noqa: E402

st.set_page_config(page_title="Kargo Gecikme Riski", page_icon="📦", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_DIR / "app_bundle.joblib")


try:
    B = load_bundle()
except FileNotFoundError:
    st.error("Model dosyası bulunamadı (outputs/models/app_bundle.joblib). "
             "Önce `scripts/04_bulgular.py` ve `scripts/06_arayuz_modeli.py` çalıştırılmalıdır.")
    st.stop()

L = B["lookups"]
med = L["medians"]
sellers = L["seller"].sort_values("seller_prev_orders", ascending=False).head(2000)
DMIN, DMAX = (pd.Timestamp(x).date() for x in B["date_range"])
fmt_d = lambda x: x.strftime("%d.%m.%Y")  # noqa: E731


def tr_num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------- Kenar çubuğu: model seçimi ve okuma kılavuzu ----------------
with st.sidebar:
    st.header("Model seçimi")
    secenekler = ["varsayilan"] + list(MODEL_AD)
    secim = st.radio("Tahminde kullanılacak model", secenekler,
                     format_func=lambda m: "Doğrulamada en başarılı model (önerilen)" if m == "varsayilan" else MODEL_AD[m])
    MODEL = {a: (B["default"][a] if secim == "varsayilan" else secim) for a in ASAMALAR}
    for a in ASAMALAR:
        m = B["metrics"][(a, MODEL[a])]
        st.markdown(f"**{a} – {ASAMA_AD[a]}:** {MODEL_AD[MODEL[a]]} ({STRATEJI_AD.get(m['strateji'], m['strateji'])})  \n"
                    f"Doğrulama ROC-AUC {tr_num(m['val_roc_auc'], 3)} · Test ROC-AUC {tr_num(m['roc_auc'], 3)} · "
                    f"Eşik {tr_num(m['threshold'])}")
    st.caption("Varsayılan model, her aşamada doğrulama döneminde en yüksek ROC-AUC değerine sahip modeldir. "
               "Test sonuçları model seçiminde kullanılmamıştır.")
    st.header("Nasıl okunur?")
    st.markdown(
        "- **Model risk skoru** 0–1 arasında bir puandır. Model olasılıkları kalibre edilmediği için "
        "skor, gerçek gecikme olasılığı olarak değil, gönderileri riske göre sıralamaya yarayan göreli bir değer olarak okunmalıdır.\n"
        "- **Karar eşiği** her model için doğrulama döneminde F1'i en yüksek yapan değerdir. "
        "Skor eşiğin üstündeyse **YÜKSEK** risk gösterilir. **ORTA** düzey (eşiğin yarısı ile eşik arası) analizde "
        "kullanılmamış, yalnızca arayüzde eşiğe yaklaşan gönderileri ayırt etmek için **sezgisel** olarak tanımlanmıştır; "
        "eşiğin yarısının altı **DÜŞÜK** gösterilir.\n"
        "- Farklı aşamalarda ve farklı yöntemlerle üretilen skorlar **doğrudan karşılaştırılamaz**. Modeller farklı "
        "sınıf ağırlıkları, örnekleme stratejileri ve eşiklerle eğitilmiştir; her skor kendi modelinin karar eşiğiyle "
        "birlikte değerlendirilmelidir.\n"
        "- **SHAP katkıları** modelin bu tahmine hangi bilgiler üzerinden ulaştığını gösterir. "
        "Gecikmenin nedenini değil, tahmine katkıyı ifade eder.")

st.title("📦 Kargo Gönderisi Gecikme Riski")
st.caption("Araştırma prototipi. Modeller Olist veri setiyle (2016–2018) eğitilmiştir. Satıcı, güzergâh, eyalet ve "
           "platform geçmişi, not defterindeki tanımlarla ve yalnızca tahmin anından önceki siparişlerden hesaplanır "
           "(Aşama 1 için sipariş anı, Aşama 2 için kargoya teslim anı). Modeller Aralık 2017’ye kadarki siparişlerle eğitilip "
           "Ocak–Mart 2018 ile seçildiğinden, tahminler yalnızca test dönemi (Nisan–Temmuz 2018) için yapılır. "
           "Uygulama canlı operasyon verisiyle çalışmaz.")


# ---------------- Sonuç kartı ----------------
def sonuc(col, asama, frame, gercek=None):
    model = MODEL[asama]
    p, thr, r = predict_explain(B, asama, model, frame)
    level = risk_level(p, thr)
    color = {"YÜKSEK": "red", "ORTA": "orange", "DÜŞÜK": "green"}[level]
    with col:
        st.subheader(f"{asama}: {ASAMA_AD[asama]}")
        st.caption(f"Model: {MODEL_AD[model]}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Model risk skoru", tr_num(p))
        m2.metric("Karar eşiği", tr_num(thr))
        m3.markdown(f"<div style='font-size:0.875rem'>Risk düzeyi</div>"
                    f"<div style='font-size:2rem;font-weight:700;color:{ {'red': '#c0392b', 'orange': '#d68910', 'green': '#1e8449'}[color]}'>{level}</div>",
                    unsafe_allow_html=True)
        st.progress(min(max(p, 0.0), 1.0))
        st.markdown(f"**Operasyonel öneri:** {ONERI[level]}")
        if gercek is not None:
            st.markdown(gercek)

        fig, ax = plt.subplots(figsize=(6, 3.6))
        rr = r.iloc[::-1]
        ax.barh(rr["değişken"], rr["katkı"], color=np.where(rr["katkı"] > 0, "#d62728", "#2ca02c"))
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel(f"SHAP katkısı, {shap_scale(model)} ölçeği  (+ riski artırır, − azaltır)", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        with st.expander("Katkı tablosu"):
            st.dataframe(r.assign(katkı=r["katkı"].round(3)), hide_index=True, width="stretch")
    return r


def aciklama_notu():
    st.caption("Kırmızı çubuklar riski artıran, yeşil çubuklar riski azaltan katkılardır. İki aşamanın skorları "
               "farklı modellerden geldiği için birbirleriyle değil, her biri kendi karar eşiğiyle karşılaştırılmalıdır. "
               f"*{GLOB}* zamanla yavaş değiştiği için Bölüm 4.4'te açıklandığı gibi bir düzeltme terimi gibi davranır.")


tab1, tab2, tab3 = st.tabs(["📝 Yeni gönderi", "📋 Veri setinden örnek sipariş", "📊 Model karşılaştırması"])

# ================= 1) Yeni gönderi =================
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### Satıcı ve alıcı")

        def seller_label(sid):
            if sid == NEW_SELLER:
                return "Yeni / listede olmayan satıcı"
            r = sellers.loc[sid]
            return f"{sid[:8]}… · {r.seller_state} · veri setinde {int(r.seller_prev_orders)} sipariş"

        seller_id = st.selectbox("Satıcı (sipariş hacmine göre sıralı)", [NEW_SELLER] + sellers.index.tolist(),
                                 format_func=seller_label)
        known = seller_id != NEW_SELLER
        states = L["states"]
        s_state = sellers.loc[seller_id, "seller_state"] if known else "SP"
        seller_state = st.selectbox("Satıcı eyaleti", states, index=states.index(s_state) if s_state in states else 0,
                                    disabled=known, help="Kayıtlı satıcı seçildiğinde otomatik doldurulur.")
        customer_state = st.selectbox("Alıcı eyaleti", states, index=states.index("RJ"))
        z1, z2 = st.columns(2)
        seller_zip = z1.number_input("Satıcı posta kodu (ilk 5 hane)", 0, 99999,
                                     int(sellers.loc[seller_id, "seller_zip_code_prefix"]) if known else 0,
                                     disabled=known)
        cust_zip = z2.number_input("Alıcı posta kodu (ilk 5 hane)", 0, 99999, 0,
                                   help="İsteğe bağlı. Girilirse mesafe otomatik hesaplanır.")
        auto = zip_distance(L, seller_id, seller_zip, cust_zip)
        if auto is not None:
            dist = auto
            st.number_input("Satıcı–alıcı mesafesi (km)", value=round(auto, 1), disabled=True,
                            help="Posta kodlarından otomatik hesaplandı.")
        else:
            dist = st.number_input("Satıcı–alıcı mesafesi (km)", 0.0, 5000.0, float(round(med.distance_km)),
                                   help="Posta kodları girilmezse elle girilir (varsayılan: veri setindeki medyan).")

    with c2:
        st.markdown("##### Sipariş")
        d = st.date_input("Sipariş tarihi", DMAX, min_value=DMIN, max_value=DMAX, format="DD.MM.YYYY",
                          help=f"Yalnızca test dönemi ({fmt_d(DMIN)}–{fmt_d(DMAX)}). Modeller Aralık 2017'ye kadarki siparişlerle "
                               "eğitilip Ocak–Mart 2018 ile seçildiği için, daha önceki bir tarih için yapılan tahmin "
                               "bağımsız (ileriye dönük) olmaz. Geçmiş bilgiler bu tarihe göre hesaplanır.")
        h = st.slider("Sipariş saati", 0, 23, 14)
        promised = st.number_input("Söz verilen teslim süresi (gün)", 1, 90, int(round(med.promised_days)))
        ship_limit = st.number_input("Satıcının kargoya verme süresi (gün)", 0.0, 30.0,
                                     float(round(med.shipping_limit_days, 1)))
        cats = L["categories"]
        category = st.selectbox("Ürün kategorisi", cats, index=cats.index("bed_bath_table") if "bed_bath_table" in cats else 0)
        pays = L["payment_types"]
        payment = st.selectbox("Ödeme tipi", pays, index=pays.index("credit_card") if "credit_card" in pays else 0)
        installments = st.number_input("Taksit sayısı", 1, 24, 1)

    with c3:
        st.markdown("##### Paket ve tutar")
        n_items = st.number_input("Ürün adedi", 1, 20, 1)
        price = st.number_input("Ürün tutarı (BRL)", 0.0, 10000.0, float(round(med.total_price, 2)))
        freight = st.number_input("Kargo ücreti (BRL)", 0.0, 1000.0, float(round(med.total_freight, 2)))
        weight = st.number_input("Toplam ağırlık (g)", 0.0, 50000.0, float(med.total_weight_g))
        volume = st.number_input("Toplam hacim (cm³)", 0.0, 1e6, float(med.total_volume_cm3))

    st.markdown("##### Kargoya teslim bilgisi (Aşama 2)")
    teslim = st.checkbox("Gönderi kargoya teslim edildi; Aşama 2 tahmini de yapılsın", value=False)
    handover_ts, approval = None, np.nan
    if teslim:
        k1, k2, k3 = st.columns(3)
        hd = k1.date_input("Kargoya teslim tarihi", d + timedelta(days=int(round(ship_limit)) or 1), min_value=d,
                           max_value=d + timedelta(days=90), format="DD.MM.YYYY")
        hh = k2.slider("Kargoya teslim saati", 0, 23, 14)
        approval = k3.number_input("Ödeme onay süresi (saat)", 0.0, 500.0, float(round(med.approval_hours, 1)))
        handover_ts = datetime.combine(hd, time(hh))
        gun = (handover_ts - datetime.combine(d, time(h))).total_seconds() / 86400
        if gun >= 0:
            st.caption(f"Kargoya teslim süresi {tr_num(gun, 1)} gün; satıcıya tanınan süre {tr_num(ship_limit, 1)} gün "
                       f"({'geç teslim' if gun > ship_limit else 'zamanında'}). Söz verilen tarihe kalan süre "
                       f"{tr_num(promised - gun, 1)} gün.")

    siparis = Siparis(
        seller_id=seller_id, seller_state=seller_state, customer_state=customer_state,
        ts=datetime.combine(d, time(h)), promised_days=promised, shipping_limit_days=ship_limit,
        category=category, payment_type=payment, installments=installments, n_items=n_items,
        price=price, freight=freight, weight_g=weight, volume_cm3=volume, distance_km=dist,
        approval_hours=approval, handover_ts=handover_ts,
    )

    hatalar = check_inputs(siparis)
    if not (DMIN <= d <= DMAX):  # tarih kutusu aralık dışı değeri yine de iletebilir
        hatalar.insert(0, f"Sipariş tarihi test dönemi içinde ({fmt_d(DMIN)}–{fmt_d(DMAX)}) olmalıdır. Daha önceki "
                          "tarihler modellerin eğitim ve doğrulama dönemine girer; sonraki tarihler için veri yoktur.")
    for e in hatalar:
        st.error(e)
    if st.button("Gecikme riskini hesapla", type="primary", disabled=bool(hatalar)):
        frame = build_frame(B, siparis)
        st.divider()
        r1, r2 = st.columns(2, gap="large")
        sonuc(r1, "Aşama 1", frame)
        if teslim:
            sonuc(r2, "Aşama 2", frame)
        else:
            with r2:
                st.subheader(f"Aşama 2: {ASAMA_AD['Aşama 2']}")
                st.info("Kargoya teslim bilgisi girildiğinde, aynı gönderinin bu aşamadaki risk skoru burada gösterilir.")
        aciklama_notu()
        with st.expander("Hesaplanan geçmiş ve yoğunluk bilgileri"):
            st.caption("Bu değerler kullanıcıdan istenmez; not defterindeki tanımlarla, yalnızca tahmin anından önce "
                       "sonuçlanmış (geçmiş performans) ya da verilmiş (yoğunluk) siparişlerden hesaplanır.")
            keys = ["platform_orders_7d", "seller_orders_30d", "seller_prev_orders", "seller_age_days",
                    "seller_hist_late_rate", "seller_hist_avg_days", "seller_hist_n", "route_hist_late_rate",
                    "route_hist_avg_days", "route_hist_n", "cstate_hist_late_rate", "cstate_hist_avg_days",
                    "glob_hist_late_rate"]
            def _v(k):
                v = frame.iloc[0].get(k, np.nan)
                if pd.isna(v):
                    return "–"
                if "late_rate" in k:
                    return f"%{100 * v:.1f}".replace(".", ",")
                return tr_num(v, 0) if ("_n" in k or "orders" in k or "prev" in k) else tr_num(v, 1)
            tablo = pd.DataFrame({"Değişken": [tr(k) for k in keys],
                                  "Aşama 1 (sipariş anı)": [_v(k) for k in keys],
                                  "Aşama 2 (kargoya teslim anı)": [_v(k + "_h") if "hist" in k else "aynı" for k in keys]})
            if not teslim:
                tablo = tablo.drop(columns="Aşama 2 (kargoya teslim anı)")
            st.dataframe(tablo, hide_index=True, width="stretch", height=35 * (len(tablo) + 1) + 3)

# ================= 2) Veri setinden örnek sipariş =================
with tab2:
    E = B["examples"]
    st.write("Test döneminden (Nisan–Temmuz 2018) seçilmiş gerçek Olist siparişleri. Aynı siparişin sipariş anındaki "
             "ve kargoya teslim anındaki risk skoru yan yana gösterilir; gerçek teslim sonucu da bilindiği için "
             "iki aşamalı tahminin katkısı doğrudan izlenebilir.")

    def ornek_label(i):
        o = E.loc[i]
        sonuc_ = f"{int(o.delay_days)} gün gecikti" if o.is_late else "zamanında teslim"
        return (f"{o.order_purchase_timestamp:%d.%m.%Y} · {o.seller_state}→{o.customer_state} · "
                f"{o.main_category} · {sonuc_}")

    i = st.selectbox("Sipariş", E.index, index=min(1, len(E) - 1), format_func=ornek_label)
    o = E.loc[[i]]
    r = o.iloc[0]
    ozet = pd.DataFrame({
        "Bilgi": ["Sipariş tarihi", "Güzergâh", "Mesafe", "Söz verilen süre", "Kargoya teslim süresi",
                  "Satıcıya tanınan süre", "Teslimde söz verilen tarihe kalan", "Gerçek sonuç"],
        "Değer": [f"{r.order_purchase_timestamp:%d.%m.%Y %H:%M}", f"{r.seller_state} → {r.customer_state}",
                  f"{r.distance_km:.0f} km", f"{tr_num(r.promised_days, 1)} gün", f"{tr_num(r.handover_days, 1)} gün",
                  f"{tr_num(r.shipping_limit_days, 1)} gün", f"{tr_num(r.remaining_days_at_handover, 1)} gün",
                  f"Söz verilen tarihten {int(r.delay_days)} gün sonra teslim" if r.is_late else "Zamanında teslim"],
    })
    st.dataframe(ozet, hide_index=True, width=620)
    gercek = (":red[**Gerçek sonuç: gecikti**]" if r.is_late else ":green[**Gerçek sonuç: zamanında teslim**]")
    r1, r2 = st.columns(2, gap="large")
    sonuc(r1, "Aşama 1", o, gercek)
    sonuc(r2, "Aşama 2", o, gercek)
    st.caption("Örnek siparişler bu aşamalarda hesaplanmış gerçek özellik değerleriyle (sipariş ve teslim anı itibarıyla "
               "geçmiş performans dahil) değerlendirilir.")
    aciklama_notu()

# ================= 3) Model karşılaştırması =================
with tab3:
    rows = []
    for (a, m), v in B["metrics"].items():
        rows.append({"Aşama": f"{a} ({ASAMA_AD[a].lower()})", "Model": MODEL_AD[m],
                     "Dengesizlik stratejisi": STRATEJI_AD.get(v["strateji"], v["strateji"]),
                     "Doğrulama ROC-AUC": tr_num(v["val_roc_auc"], 3), "Test ROC-AUC": tr_num(v["roc_auc"], 3),
                     "Test ROC-AUC %95 GA": f"{tr_num(v['roc_auc_lo'], 3)} – {tr_num(v['roc_auc_hi'], 3)}",
                     "Test PR-AUC": tr_num(v["pr_auc"], 3), "Test F1": tr_num(v["f1"], 3),
                     "Karar eşiği": tr_num(v["threshold"]),
                     "Varsayılan": "✓" if B["default"][a] == m else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Varsayılan model doğrulama döneminin sonuçlarına göre belirlenmiştir. Test sonuçları yalnızca raporlama "
               "amacıyla gösterilir; kullanıcı kenar çubuğundan dört modelden herhangi birini seçebilir.")
