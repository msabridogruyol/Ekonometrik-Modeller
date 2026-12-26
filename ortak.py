"""Veri yükleme, örnek veri ve alt bilgi — Ekonometrik Test Paketi.
© Mustafa Sabri Doğruyol · https://msabridogruyol.com
"""
import io
import sys

import numpy as np
import pandas as pd

SITE = "https://msabridogruyol.com"
SAYFA = SITE + "/araclar/ekonometrik-test-paketi/"
TARAYICIDA = sys.platform == "emscripten"  # Pyodide/stlite: araç msabridogruyol.com içinde çalışıyor
KAYNAK = "https://github.com/msabridogruyol/Ekonometrik-Modeller"


def _sayisallastir(df: pd.DataFrame) -> pd.DataFrame:
    """Metin olarak okunmuş sayısal sütunları (ör. '1.234,5') sayıya çevirir."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            s = out[c].astype(str).str.strip()
            dogrudan = pd.to_numeric(s, errors="coerce")
            virgullu = pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
            out[c] = virgullu if virgullu.notna().sum() > dogrudan.notna().sum() else dogrudan
    return out


def dosya_oku(dosya) -> pd.DataFrame:
    """Excel (.xlsx/.xls) ya da CSV dosyasını ilk sütun indeks olacak biçimde okur."""
    ad = dosya.name.lower()
    if ad.endswith(".csv"):
        ham = dosya.getvalue()
        for kod in ("utf-8-sig", "cp1254", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(ham), index_col=0, sep=None, engine="python", encoding=kod)
                break
            except UnicodeDecodeError:
                continue
    else:
        df = pd.read_excel(dosya, index_col=0)
    return _sayisallastir(df).select_dtypes(include=[np.number])


def ornek_veri() -> pd.DataFrame:
    """Yapay aylık örnek seriler (2015–2024, 120 gözlem). Gerçek istatistik değildir.

    - faiz            : durağan AR(1) seri
    - tufe_endeksi    : sürüklenmeli rassal yürüyüş, I(1)
    - kur             : I(1); tufe_endeksi ile eşbütünleşik
    - sanayi_uretimi  : trend ve mevsimsellik içeren seri
    """
    rng = np.random.default_rng(42)
    n = 120
    donem = pd.period_range("2015-01", periods=n, freq="M").astype(str)
    faiz = np.empty(n)
    faiz[0] = 10.0
    for t in range(1, n):
        faiz[t] = 10 + 0.6 * (faiz[t - 1] - 10) + rng.normal(0, 0.8)
    tufe = 100 + np.cumsum(0.9 + rng.normal(0, 1.2, n))
    kur = 2.5 + 0.045 * tufe + rng.normal(0, 0.25, n)
    ay = np.arange(n)
    sanayi = 95 + 0.15 * ay + 4 * np.sin(2 * np.pi * ay / 12) + rng.normal(0, 1.5, n)
    df = pd.DataFrame(
        {"faiz": faiz, "tufe_endeksi": tufe, "kur": kur, "sanayi_uretimi": sanayi},
        index=pd.Index(donem, name="donem"),
    )
    return df.round(3)


def alt_bilgi_html() -> str:
    return f"""
<div style="margin-top:48px;padding:20px 0 8px;border-top:1px solid rgba(176,141,87,0.35);
            font-size:12px;line-height:1.7;color:#A4A7AA;">
  <b style="color:#F3F3F4;">Ekonometrik Test Paketi</b> · Mustafa Sabri Doğruyol tarafından geliştirildi.
  Sonuçlar eğitim ve ön analiz amaçlıdır; akademik ya da resmî çalışmalarda yöntem varsayımlarını ayrıca doğrulayın.<br>
  <a href="{SAYFA}" target="_blank" style="color:#CDAE7A;">Araç hakkında</a> ·
  <a href="{SITE}" target="_blank" style="color:#CDAE7A;">msabridogruyol.com</a> ·
  <a href="{KAYNAK}" target="_blank" style="color:#CDAE7A;">Kaynak kod</a>
  <br>{"Dosyalarınız tarayıcınızda işlenir; hiçbir sunucuya gönderilmez." if TARAYICIDA else "Yüklediğiniz dosyalar yalnızca bu oturumda işlenir, saklanmaz."}
</div>"""


def tasima_notu(st) -> None:
    """Eski Streamlit Cloud adresinde çalışırken kullanıcıyı sitedeki güncel adrese yönlendirir."""
    if not TARAYICIDA:
        st.info(f"Bu aracın güncel ve her zaman açık sürümü artık sitemde çalışıyor: [{SAYFA}]({SAYFA})")


def ornek_panel() -> pd.DataFrame:
    """Yapay panel verisi (uzun format): 8 birim × 35 yıl. Gerçek istatistik değildir.
    log_uretim ve log_ihracat her birimde eşbütünleşiktir; log_fiyat durağandır."""
    rng = np.random.default_rng(7)
    satir = []
    for i, b in enumerate("ABCDEFGH"):
        T = 35
        x = 3 + np.cumsum(0.02 + rng.normal(0, 0.05, T))
        y = 1 + i * 0.1 + 0.9 * x + rng.normal(0, 0.04, T)
        f = np.zeros(T)
        for t in range(1, T):
            f[t] = 0.5 * f[t - 1] + rng.normal(0, 0.1)
        for t in range(T):
            satir.append({"birim": f"Birim {b}", "donem": str(1990 + t), "log_uretim": round(y[t], 4),
                          "log_ihracat": round(x[t], 4), "log_fiyat": round(f[t] + 4, 4)})
    return pd.DataFrame(satir)
