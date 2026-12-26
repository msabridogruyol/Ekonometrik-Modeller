"""Veri bölümü — Ekonometrik Test Paketi ve İstatistik Analiz Paketi için ortak.
© Mustafa Sabri Doğruyol · https://msabridogruyol.com

Akış: 1) kaynak (dosya / örnek / yapıştır) → 2) sütun rolleri → 3) hazırlık (eksik veri, dönüşüm) → 4) önizleme.
Dosyalar tarayıcıda okunur; hiçbir yere gönderilmez.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

YOK = "(yok)"
DONUSUMLER = ["Yok", "Doğal log", "Birinci fark", "Log fark (×100)", "Yüzde değişim"]


# ─────────────────────────────────────────
# Okuma
# ─────────────────────────────────────────

def _csv(ham: bytes) -> pd.DataFrame:
    for kod in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            metin = ham.decode(kod)
            break
        except UnicodeDecodeError:
            continue
    return _metin_tablo(metin)


def _metin_tablo(metin: str) -> pd.DataFrame:
    ilk = next((s for s in metin.splitlines() if s.strip()), "")
    ayrac = "\t" if "\t" in ilk else (";" if ilk.count(";") >= max(1, ilk.count(",")) else ",")
    return pd.read_csv(io.StringIO(metin), sep=ayrac, dtype=str, keep_default_na=False, na_values=["", "NA", "N/A", "-", "..", "nan", "NaN"])


def sayiya(s: pd.Series) -> pd.Series:
    """Metin sütununu sayıya çevirir; '1.234,5' ve '1,234.5' biçimlerini tanır."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace("\u00a0", "", regex=False).str.replace(" ", "", regex=False)
    t = t.str.replace("%", "", regex=False)
    t = t.where(~t.isin(["", "nan", "NaN", "None", "-", ".."]), None)
    a = pd.to_numeric(t, errors="coerce")
    b = pd.to_numeric(t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    return b if b.notna().sum() > a.notna().sum() else a


def sayisal_mi(s: pd.Series, esik: float = 0.8) -> bool:
    dolu = s.dropna()
    dolu = dolu[dolu.astype(str).str.strip() != ""]
    if not len(dolu):
        return False
    return sayiya(dolu).notna().mean() >= esik


def _tarih_benzeri(s: pd.Series) -> bool:
    ornek = s.dropna().astype(str).head(20)
    if not len(ornek):
        return False
    desen = re.compile(r"^(\d{4}([-/.]\d{1,2}([-/.]\d{1,2})?)?|\d{4}\s*[QqÇç]\s*\d|\d{4}M\d{1,2}|\d{1,2}[./-]\d{4}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})$")
    return ornek.str.strip().str.match(desen).mean() >= 0.8


def _kimlik_benzeri(ad: str, s: pd.Series) -> bool:
    """Satır numarası ya da kimlik sütunu mu? (ör. id, no, gozlem; ya da 1, 2, 3, … diye artan tam sayılar)"""
    if re.fullmatch(r"(id|no|n|sira|sıra|gozlem|gözlem|obs|index|kayit|kayıt|sicil)(_?no)?", str(ad).strip().lower()):
        return True
    v = sayiya(s).dropna()
    return len(v) > 5 and v.is_unique and (v % 1 == 0).all() and (v.diff().dropna() == 1).all()


def _yil_benzeri(s: pd.Series) -> bool:
    v = sayiya(s).dropna()
    return len(v) > 3 and (v % 1 == 0).all() and v.between(1800, 2200).all() and v.is_monotonic_increasing


# ─────────────────────────────────────────
# Arayüz
# ─────────────────────────────────────────

def veri_paneli(st, tur: str, ornek_fn, bicim_metni: str):
    """tur: 'eko' (zaman serisi / panel) ya da 'ist' (kesit). Hazır veri sözlüğü ya da None döndürür."""
    st.markdown("#### 1 · Veri")
    kaynaklar = ["Dosya yükle", "Örnek veri", "Tablo yapıştır"]
    if st.session_state.get("ornek") and "veri_kaynak" not in st.session_state:
        st.session_state["veri_kaynak"] = "Örnek veri"
    kaynak = st.radio("Veri kaynağı", kaynaklar, horizontal=True, key="veri_kaynak", label_visibility="collapsed")

    ham, ad = None, None
    if kaynak == "Dosya yükle":
        dosya = st.file_uploader("Excel ya da CSV dosyası", type=["xlsx", "xls", "csv", "txt"], key="veri_dosya",
                                 help=bicim_metni)
        st.caption(bicim_metni)
        if dosya is None:
            return None
        try:
            if dosya.name.lower().endswith((".csv", ".txt")):
                ham = _csv(dosya.getvalue())
            else:
                xl = pd.ExcelFile(dosya)
                sayfa = xl.sheet_names[0]
                if len(xl.sheet_names) > 1:
                    sayfa = st.selectbox("Excel sayfası", xl.sheet_names, key="veri_sayfa")
                ham = xl.parse(sayfa, dtype=object)
            ad = dosya.name
        except Exception as e:
            st.error(f"Dosya okunamadı: {e}. Dosyanın Excel (.xlsx) ya da virgül, noktalı virgül veya sekmeyle ayrılmış CSV olduğundan emin olun.")
            return None
    elif kaynak == "Örnek veri":
        ham = ornek_fn().reset_index()
        ad = "Örnek veri (yapay)"
        st.caption("Yapay olarak üretilmiş örnek veri; gerçek istatistik değildir.")
    else:
        metin = st.text_area("Tabloyu yapıştırın (Excel'den kopyalayabilirsiniz; ilk satır sütun adları)", height=160, key="veri_metin",
                             placeholder="donem\tfaiz\tkur\n2015-01\t10,2\t7,04\n2015-02\t9,8\t7,11")
        if not metin.strip():
            return None
        try:
            ham = _metin_tablo(metin)
            ad = "Yapıştırılan tablo"
        except Exception as e:
            st.error(f"Tablo okunamadı: {e}")
            return None

    ham = ham.copy()
    ham.columns = [str(c).strip() or f"sutun_{i + 1}" for i, c in enumerate(ham.columns)]
    ham = ham.loc[:, ~pd.Index(ham.columns).duplicated()]
    ham = ham.dropna(how="all").dropna(axis=1, how="all")
    if ham.empty or ham.shape[1] < 1:
        st.error("Tabloda veri bulunamadı.")
        return None

    sayisal = [c for c in ham.columns if sayisal_mi(ham[c])]
    metinsel = [c for c in ham.columns if c not in sayisal]
    notlar: list[str] = []

    # ── 2 · Sütun rolleri ──
    st.markdown("#### 2 · Sütunlar")
    if tur == "eko":
        aday = next((c for c in ham.columns if _tarih_benzeri(ham[c]) or _yil_benzeri(ham[c])), None)
        if aday is None and metinsel:
            aday = metinsel[0]
        secenek = [YOK] + list(ham.columns)
        c1, c2 = st.columns(2)
        donem = c1.selectbox("Dönem sütunu", secenek, index=secenek.index(aday) if aday in secenek else 0, key="veri_donem",
                             help="Yıl, ay ya da tarih sütunu. Yoksa satır sırası kullanılır.")
        birim_sec = [YOK] + [c for c in ham.columns if c != donem]
        birim = c2.selectbox("Birim sütunu (panel verisi için, isteğe bağlı)", birim_sec, key="veri_birim",
                             help="Uzun formatta panel verisi: her satır bir birim (ülke, il, firma) ve bir dönem.")
        degisken_aday = [c for c in sayisal if c not in (donem, birim)]
        seriler = st.multiselect("Analiz edilecek seriler", degisken_aday, default=degisken_aday, key="veri_seriler")
        kategorik: list[str] = []
    else:
        secenek = [YOK] + list(ham.columns)
        aday = next((c for c in ham.columns if _kimlik_benzeri(c, ham[c])), None)
        if aday is None:
            aday = next((c for c in metinsel if ham[c].nunique() == len(ham)), YOK)
        c1, c2 = st.columns(2)
        donem = c1.selectbox("Gözlem adı sütunu (isteğe bağlı)", secenek, index=secenek.index(aday), key="veri_gozlem")
        birim = YOK
        kat_aday = [c for c in ham.columns if c != donem and (c in metinsel or (c in sayisal and sayiya(ham[c]).nunique() <= 6))]
        kategorik = c2.multiselect("Kategorik (grup) değişkenler", [c for c in ham.columns if c != donem],
                                   default=[c for c in kat_aday if c in metinsel], key="veri_kategorik",
                                   help="Grup karşılaştırmaları ve ki-kare testi için. Ör. cinsiyet, bölüm, mağaza.")
        degisken_aday = [c for c in sayisal if c != donem and c not in kategorik]
        seriler = st.multiselect("Sayısal değişkenler", degisken_aday, default=degisken_aday, key="veri_seriler")

    if not seriler:
        st.warning("En az bir sayısal sütun seçin.")
        return None

    # Sayıya çevirme ve sorunlu hücreler
    sayi = pd.DataFrame({c: sayiya(ham[c]) for c in seriler})
    sorunlu = {c: int((ham[c].notna() & (ham[c].astype(str).str.strip() != "") & sayi[c].isna()).sum()) for c in seriler}
    sorunlu = {c: n for c, n in sorunlu.items() if n}
    if sorunlu:
        notlar.append("Sayıya çevrilemeyen hücreler boş kabul edildi: " + ", ".join(f"{c} ({n})" for c, n in sorunlu.items()))
    sabit = [c for c in seriler if sayi[c].nunique(dropna=True) <= 1]
    if sabit:
        notlar.append("Sabit (tek değerli) sütunlar çıkarıldı: " + ", ".join(sabit))
        seriler = [c for c in seriler if c not in sabit]
        sayi = sayi[seriler]
        if not seriler:
            st.error("Seçilen sütunların hepsi sabit; analiz yapılamaz.")
            return None

    # ── 3 · Hazırlık ──
    st.markdown("#### 3 · Hazırlık")
    eksik_say = int(sayi.isna().sum().sum())
    if tur == "eko":
        eksik_sec = ["Her testte eksik gözlemleri çıkar", "Doğrusal interpolasyon (aradaki boşlukları doldur)", "Eksik satırları tamamen çıkar"]
    else:
        eksik_sec = ["Her analizde eksik gözlemleri çıkar", "Eksik satırları tamamen çıkar", "Sütun ortalamasıyla doldur"]
    c1, c2 = st.columns([3, 2])
    eksik = c1.selectbox(f"Eksik değerler ({eksik_say} hücre)", eksik_sec, key="veri_eksik", disabled=eksik_say == 0)

    kat_df = pd.DataFrame({c: ham[c].astype(str).str.strip().where(ham[c].notna(), None) for c in kategorik}) if kategorik else pd.DataFrame(index=ham.index)
    meta = pd.DataFrame(index=ham.index)
    if donem != YOK:
        meta["__donem"] = ham[donem].astype(str).str.strip()
    if birim != YOK:
        meta["__birim"] = ham[birim].astype(str).str.strip()

    if eksik.startswith("Eksik satırları"):
        iyi = sayi.notna().all(axis=1)
        sayi, kat_df, meta = sayi[iyi], kat_df[iyi], meta[iyi]
    elif eksik.startswith("Sütun ortalaması"):
        sayi = sayi.fillna(sayi.mean())

    donusum = {}
    if tur == "eko":
        tablo = pd.DataFrame({"Seri": seriler, "Dönüşüm": ["Yok"] * len(seriler),
                              "Gözlem": [int(sayi[c].notna().sum()) for c in seriler],
                              "En küçük": [round(float(sayi[c].min()), 4) for c in seriler]})
        with c2:
            st.caption("Dönüşüm: tablodaki 'Dönüşüm' sütunundan seri başına seçin.")
        duz = st.data_editor(tablo, key="veri_donusum", hide_index=True, width="stretch",
                             column_config={"Dönüşüm": st.column_config.SelectboxColumn("Dönüşüm", options=DONUSUMLER, required=True),
                                            "Seri": st.column_config.TextColumn(disabled=True),
                                            "Gözlem": st.column_config.NumberColumn(disabled=True),
                                            "En küçük": st.column_config.NumberColumn(disabled=True)},
                             disabled=["Seri", "Gözlem", "En küçük"])
        donusum = dict(zip(duz["Seri"], duz["Dönüşüm"]))

    # ── Panel ve zaman serisi yapısı ──
    panel = None
    if tur == "eko" and birim != YOK:
        uzun = pd.concat([meta, sayi], axis=1)
        if "__donem" in uzun:
            uzun = uzun.sort_values(["__birim", "__donem"], kind="stable")
        if eksik.startswith("Doğrusal"):
            uzun[seriler] = uzun.groupby("__birim", sort=False)[seriler].transform(lambda s: s.interpolate(limit_area="inside"))
        uzun_d, ad_harita = _donustur_grup(uzun, seriler, donusum, "__birim", notlar)
        birimler = list(dict.fromkeys(uzun_d["__birim"]))
        panel = {"uzun": uzun_d.rename(columns={"__birim": "birim", "__donem": "donem"}), "degiskenler": list(ad_harita.values()), "birimler": birimler}
        secili = st.selectbox("Zaman serisi testleri için birim", birimler, key="veri_ts_birim",
                              help="Durağanlık, nedensellik, eşbütünleşme ve tahmin sekmeleri bu birimin serileriyle çalışır. Panel sekmesi tüm birimleri kullanır.")
        df = uzun_d[uzun_d["__birim"] == secili].drop(columns="__birim")
        df = df.set_index("__donem") if "__donem" in df else df.reset_index(drop=True)
        df.index.name = "donem"
        df = df[list(ad_harita.values())]
    else:
        df = sayi.copy()
        if "__donem" in meta:
            idx = meta["__donem"]
            if tur == "eko" and idx.duplicated().any():
                notlar.append("Dönem sütununda tekrar eden değerler var. Veri panel ise 'Birim sütunu'nu seçin.")
            df.index = idx.values
            df.index.name = "donem" if tur == "eko" else "gozlem"
        if tur == "eko":
            if eksik.startswith("Doğrusal"):
                df = df.interpolate(limit_area="inside")
            df, ad_harita = _donustur(df, seriler, donusum, notlar)
        if tur == "ist" and len(kat_df.columns):
            kat_df.index = df.index

    if tur == "eko":
        n_etkin = int(df.dropna(how="all").shape[0])
        if n_etkin < 30:
            notlar.append(f"Gözlem sayısı az (n = {n_etkin}). Birim kök ve eşbütünleşme testlerinin gücü düşüktür; sonuçları dikkatle yorumlayın.")

    # ── 4 · Önizleme ──
    with st.expander(f"Önizleme · {len(df)} satır × {df.shape[1]} değişken" + (f" · {len(panel['birimler'])} birim" if panel else ""), expanded=False):
        goster = pd.concat([df, kat_df], axis=1) if tur == "ist" and len(kat_df.columns) else df
        st.dataframe(goster.head(200), width="stretch")
        ozet = pd.DataFrame({"Gözlem": df.notna().sum(), "Eksik": df.isna().sum(), "Ortalama": df.mean().round(4),
                             "Std. sapma": df.std().round(4), "En küçük": df.min().round(4), "En büyük": df.max().round(4)})
        st.dataframe(ozet, width="stretch")
    for n in dict.fromkeys(notlar):
        st.warning(n)

    return {"df": df, "ad": ad, "panel": panel, "kategorik": kat_df, "notlar": notlar}


def _donustur(df: pd.DataFrame, seriler, donusum: dict, notlar: list):
    out, harita = pd.DataFrame(index=df.index), {}
    for c in seriler:
        s, yeni = _tek_donusum(df[c], donusum.get(c, "Yok"), c, notlar)
        out[yeni] = s
        harita[c] = yeni
    return out, harita


def _donustur_grup(uzun: pd.DataFrame, seriler, donusum: dict, grup: str, notlar: list):
    donusum = dict(donusum)
    for c in seriler:
        if donusum.get(c) in ("Doğal log", "Log fark (×100)") and (uzun[c].dropna() <= 0).any():
            notlar.append(f"'{c}' sıfır ya da negatif değer içerdiği için logaritması alınamadı; dönüştürülmeden kullanıldı.")
            donusum[c] = "Yok"
    harita = {c: _yeni_ad(c, donusum.get(c, "Yok")) for c in seriler}
    parcalar = []
    for _, g in uzun.groupby(grup, sort=False):
        g = g.copy()
        for c in seriler:
            g[harita[c]] = _tek_donusum(g[c], donusum.get(c, "Yok"), c, notlar, sessiz=True)[0]
        parcalar.append(g)
    sonuc = pd.concat(parcalar)
    tut = [k for k in ["__birim", "__donem"] if k in sonuc] + list(harita.values())
    return sonuc[tut], harita


def _yeni_ad(c: str, d: str) -> str:
    return {"Yok": c, "Doğal log": f"ln({c})", "Birinci fark": f"Δ{c}", "Log fark (×100)": f"Δln({c})×100", "Yüzde değişim": f"%Δ{c}"}.get(d, c)


def _tek_donusum(s: pd.Series, d: str, c: str, notlar: list, sessiz: bool = False):
    yeni = _yeni_ad(c, d)
    if d in ("Doğal log", "Log fark (×100)") and (s.dropna() <= 0).any():
        if not sessiz:
            notlar.append(f"'{c}' sıfır ya da negatif değer içerdiği için logaritması alınamadı; dönüştürülmeden kullanıldı.")
        return s, c
    if d == "Doğal log":
        return np.log(s), yeni
    if d == "Birinci fark":
        return s.diff(), yeni
    if d == "Log fark (×100)":
        return np.log(s).diff() * 100, yeni
    if d == "Yüzde değişim":
        return s.pct_change(fill_method=None) * 100, yeni
    return s, yeni
