import warnings
import numpy as np
import pandas as pd
import streamlit as st
from ortak import ornek_veri, ornek_panel, alt_bilgi_html, tasima_notu
from veri import veri_paneli
import ekonometri as E
import io
from itertools import permutations
# ─────────────────────────────────────────
# KURAL TABANLI YORUM MOTORU
# ─────────────────────────────────────────

# ─────────────────────────────────────────
# NEDENSELLİK YARDIMCILARI (Toda-Yamamoto, Hsiao)
# ─────────────────────────────────────────
def _gecikmeli(y: pd.Series, x: pd.Series, py: int, px: int) -> pd.DataFrame:
    d = {"y": y}
    for i in range(1, py + 1):
        d[f"y_L{i}"] = y.shift(i)
    for i in range(1, px + 1):
        d[f"x_L{i}"] = x.shift(i)
    return pd.DataFrame(d).dropna()


def toda_yamamoto_test(y: pd.Series, x: pd.Series, p: int, d_max: int):
    """Toda-Yamamoto (1995): y denklemine p + d_max gecikme konur, x'in yalnızca ilk p gecikmesi
    sıfır kısıtıyla Wald (χ²) testine tabi tutulur. Döner: (χ², p-değeri, sd)."""
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    k = p + d_max
    data = _gecikmeli(y, x, k, k)
    res = OLS(data["y"], add_constant(data.drop(columns="y"))).fit()
    kisit = ", ".join(f"x_L{i} = 0" for i in range(1, p + 1))
    w = res.wald_test(kisit, use_f=False, scalar=True)
    return float(w.statistic), float(w.pvalue), p


def hsiao_test(y: pd.Series, x: pd.Series, max_gecikme: int):
    """Hsiao (1981) iki aşamalı yöntem: önce y'nin kendi gecikmesi (m*) AIC ile, ardından m* sabitken
    x'in gecikmesi (n*) AIC ile seçilir; x gecikmelerinin ortak anlamlılığı F testiyle sınanır.
    Döner: (F, p-değeri, m*, n*)."""
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    M = max(1, min(max_gecikme, len(y.dropna()) // 4))
    ortak = M  # tüm modeller aynı örneklemle karşılaştırılsın
    def aic(py, px):
        d = _gecikmeli(y, x, ortak, ortak)
        cols = [f"y_L{i}" for i in range(1, py + 1)] + [f"x_L{i}" for i in range(1, px + 1)]
        return OLS(d["y"], add_constant(d[cols])).fit().aic
    m_s = min(range(1, M + 1), key=lambda m: aic(m, 0))
    n_s = min(range(1, M + 1), key=lambda n: aic(m_s, n))
    data = _gecikmeli(y, x, m_s, n_s)
    res = OLS(data["y"], add_constant(data.drop(columns="y"))).fit()
    f = res.f_test(", ".join(f"x_L{i} = 0" for i in range(1, n_s + 1)))
    return float(np.squeeze(f.fvalue)), float(f.pvalue), m_s, n_s


def _karar_str(karar_val: str) -> str:
    """Karar sütunundan temiz metin çıkar."""
    return karar_val.replace("🟢","").replace("🔴","").replace("🟡","").strip()

def interpret_results(test_name: str, df_res: pd.DataFrame, alpha: float) -> str:
    """
    Test sonuç tablosunu satır satır okuyarak kural tabanlı Türkçe yorum üretir.
    """
    lines = []
    sig_count = 0
    total = 0

    # ── Durağanlık testleri ──────────────────────────────────────
    if test_name in ("ADF", "PP", "DF-GLS"):
        lines.append(f"**{test_name} Testi — İstatistiksel Yorum**\n")
        grouped = df_res.groupby("Değişken") if "Değişken" in df_res.columns else [(None, df_res)]
        for var, grp in (df_res.groupby("Değişken") if "Değişken" in df_res.columns else [("", df_res)]):
            var_lines = []
            for _, row in grp.iterrows():
                total += 1
                stat = row.get("İstatistik", "")
                p    = row.get("p-value", 1)
                lag  = row.get("Optimal Lag", row.get("Lag", "—"))
                c5   = row.get("Krit.5%", "")
                model= row.get("Model", "")
                karar= _karar_str(str(row.get("Karar", "")))
                durag = p <= alpha
                if durag: sig_count += 1
                try:
                    stat_f = f"{float(stat):.4f}"
                    p_f    = f"{float(p):.4f}"
                except (TypeError, ValueError):
                    stat_f = str(stat)
                    p_f    = str(p)
                yorum_c = (
                    f"  - **{model}:** t-istatistiği = {stat_f}, p = {p_f}"
                    f"{f', optimal gecikme = {lag}' if lag not in ('—', None, '') else ''}. "
                    f"Kritik değer (%5) = {c5}. "
                )
                if durag:
                    yorum_c += f"**H₀ reddedildi** — seri %{alpha*100:g} anlamlılık düzeyinde durağandır (I(0))."
                else:
                    yorum_c += f"**H₀ reddedilemedi** — seri durağan değildir, fark alınması gerekebilir."
                var_lines.append(yorum_c)
            lines.append(f"**{var}**")
            lines.extend(var_lines)
            lines.append("")

    elif test_name == "KPSS":
        lines.append("**KPSS Testi — İstatistiksel Yorum**\n")
        lines.append("> ⚠️ KPSS'de H₀ 'seri durağandır' şeklindedir — diğer testlerin tersidir.\n")
        for _, row in df_res.iterrows():
            total += 1
            var   = row.get("Değişken","")
            model = row.get("Model","")
            stat  = row.get("İstatistik","")
            p     = row.get("p-value", 0)
            c5    = row.get("Krit.5%","")
            durag = p >= alpha  # KPSS'de p > alpha → durağan
            if durag: sig_count += 1
            sonuc = "**H₀ reddedilemedi** — seri durağandır." if durag else "**H₀ reddedildi** — seri durağan değildir."
            lines.append(f"- **{var} / {model}:** istatistik = {stat:.4f}, p = {p:.4f}, Krit.5% = {c5}. {sonuc}")
        lines.append("")

    elif test_name == "Zivot-Andrews":
        lines.append("**Zivot-Andrews Testi — İstatistiksel Yorum**\n")
        lines.append("> Kırılma noktası veriyi tarayarak minimum t-istatistiğini veren gözlemde belirlenir.\n")
        for _, row in df_res.iterrows():
            total += 1
            var   = row.get("Değişken","")
            model = row.get("Model","")
            stat  = row.get("İstatistik","")
            p     = row.get("p-value",1)
            bp    = row.get("Kırılma Noktası","")
            c5    = row.get("Krit.5%","")
            durag = p <= alpha
            if durag: sig_count += 1
            sonuc = f"**H₀ reddedildi** — yapısal kırılma ({bp}) dahil seri durağandır." if durag else f"**H₀ reddedilemedi** — kırılma ({bp}) ile bile seri durağan değildir."
            lines.append(f"- **{var} / {model}:** t = {stat:.4f}, p = {p:.4f}, Krit.5% = {c5}. {sonuc}")
        lines.append("")

    # ── Nedensellik testleri ─────────────────────────────────────
    elif test_name in ("Granger", "Toda-Yamamoto", "Hsiao"):
        lines.append(f"**{test_name} Nedensellik Testi — İstatistiksel Yorum**\n")
        for _, row in df_res.iterrows():
            total += 1
            pair  = row.get("X → Y","")
            stat  = row.get("F-stat", row.get("Chi2",""))
            p     = row.get("p-value", 1)
            lag   = row.get("Lag", row.get("Optimal Lag", row.get("Gecikme", row.get("p_opt",""))))
            anl   = p <= alpha
            if anl: sig_count += 1
            try: stat_f = f"{float(stat):.4f}"
            except: stat_f = str(stat)
            try: p_f = f"{float(p):.4f}"
            except: p_f = str(p)
            sonuc = (
                f"**Nedensellik tespit edildi** (%{alpha*100:g} anlamlılık düzeyinde). "
                f"{pair.split('→')[0].strip()}, {pair.split('→')[1].strip()} serisini açıklamada istatistiksel olarak anlamlı katkı sağlamaktadır."
            ) if anl else (
                f"**Nedensellik tespit edilemedi.** "
                f"{pair.split('→')[0].strip()} değişkeni {pair.split('→')[1].strip()} için anlamlı bir öngörü gücü sunmamaktadır."
            )
            lines.append(f"- **{pair}** (lag={lag}, stat={stat_f}, p={p_f}): {sonuc}")
        lines.append("")

    elif test_name == "ECM Nedensellik":
        lines.append("**Engle-Granger ECM Nedensellik — İstatistiksel Yorum**\n")
        lines.append("> ECM katsayısı negatif ve anlamlıysa uzun dönem nedensellik (hata düzeltme mekanizması) mevcuttur.\n")
        for _, row in df_res.iterrows():
            total += 1
            pair  = row.get("X → Y","")
            t     = row.get("ECM t-stat","")
            p     = row.get("p-value (ECM)",1)
            p_co  = row.get("p-value (Coint)","")
            anl   = p <= alpha
            if anl: sig_count += 1
            try: t_f = f"{float(t):.4f}"
            except: t_f = str(t)
            try: p_f = f"{float(p):.4f}"
            except: p_f = str(p)
            sonuc = (
                f"**Uzun dönem nedensellik mevcut** (ECM t={t_f}, p={p_f}). "
                "Hata düzeltme mekanizması çalışmakta; kısa dönem sapmalar uzun dönem dengeye yakınsamaktadır."
            ) if anl else (
                f"**Uzun dönem nedensellik tespit edilemedi** (ECM t={t_f}, p={p_f})."
            )
            lines.append(f"- **{pair}** (Koent. p={p_co}): {sonuc}")
        lines.append("")

    elif test_name == "Breitung-Candelon":
        lines.append("**Breitung-Candelon Frekans Alanı Nedensellik — İstatistiksel Yorum**\n")
        lines.append("> π/6 uzun dönem, π/4 orta dönem, π/2 kısa dönem döngüsel hareketlere karşılık gelir.\n")
        for _, row in df_res.iterrows():
            total += 1
            pair  = row.get("X → Y","")
            freq  = row.get("Frekans","")
            chi2  = row.get("Chi2","")
            p     = row.get("p-value",1)
            anl   = p <= alpha
            if anl: sig_count += 1
            try: p_f = f"{float(p):.4f}"
            except: p_f = str(p)
            sonuc = f"**Anlamlı** (p={p_f}) — bu frekansta nedensellik mevcuttur." if anl else f"Anlamlı değil (p={p_f})."
            lines.append(f"- **{pair} / {freq}:** χ²={chi2}, {sonuc}")
        lines.append("")

    # ── Eşbütünleşme testleri ─────────────────────────────────────
    elif test_name in ("Engle-Granger Eşbütünleşme", "Phillips-Ouliaris"):
        lines.append(f"**{test_name} — İstatistiksel Yorum**\n")
        for _, row in df_res.iterrows():
            total += 1
            pair  = row.get("Y ~ X","")
            stat  = row.get("İstatistik","")
            p     = row.get("p-value",1)
            c5    = row.get("Krit.5%","")
            anl   = p <= alpha
            if anl: sig_count += 1
            try: stat_f = f"{float(stat):.4f}"
            except: stat_f = str(stat)
            try: p_f = f"{float(p):.4f}"
            except: p_f = str(p)
            sonuc = (
                f"**Eşbütünleşme tespit edildi** (stat={stat_f}, p={p_f}, Krit.5%={c5}). "
                "Seriler arasında uzun dönem denge ilişkisi mevcuttur — VECM kurulabilir."
            ) if anl else (
                f"**Eşbütünleşme tespit edilemedi** (stat={stat_f}, p={p_f}). "
                "Seviyede uzun dönem ilişki kanıtlanamadı."
            )
            lines.append(f"- **{pair}:** {sonuc}")
        lines.append("")

    elif test_name == "Johansen":
        lines.append("**Johansen Eşbütünleşme Testi — İstatistiksel Yorum**\n")
        lines.append("> Trace ve Max-Eig istatistikleri kritik değeri aşarsa H₀ reddedilir — koentegrasyon vektörü sayısı artar.\n")
        r_max = 0
        for _, row in df_res.iterrows():
            total += 1
            r     = row.get("H0 (r ≤)","")
            tr    = row.get("Trace Stat","")
            cv_tr = row.get("CV Trace 5%","")
            mx    = row.get("MaxEig Stat","")
            cv_mx = row.get("CV MaxEig 5%","")
            ret_tr = str(row.get("Trace Karar","")).replace("🟢","").replace("🔴","").strip()
            ret_mx = str(row.get("MaxEig Karar","")).replace("🟢","").replace("🔴","").strip()
            tr_anl = "Ret" in ret_tr
            mx_anl = "Ret" in ret_mx
            if tr_anl: sig_count += 1; r_max = int(r) + 1
            lines.append(
                f"- **r ≤ {r}:** Trace={tr:.4f} (CV={cv_tr}) → {'**Ret**' if tr_anl else 'Red Edilemedi'} | "
                f"Max-Eig={mx:.4f} (CV={cv_mx}) → {'**Ret**' if mx_anl else 'Red Edilemedi'}"
            )
        lines.append("")
        if r_max > 0:
            lines.append(f"**Sonuç:** Trace testine göre en az **{r_max} koentegrasyon vektörü** mevcuttur. VECM({r_max}) modeli kurulabilir.")
        else:
            lines.append("**Sonuç:** Koentegrasyon ilişkisi tespit edilemedi. VAR modeli düzeyde değil farklarla kurulmalıdır.")
        lines.append("")

    elif test_name == "Gregory-Hansen":
        lines.append("**Gregory-Hansen Eşbütünleşme Testi — İstatistiksel Yorum**\n")
        lines.append("> Standart eşbütünleşme testlerinden farkı: ilişkinin yapısal kırılmayla birlikte var olup olmadığını sınar.\n")
        for _, row in df_res.iterrows():
            total += 1
            pair  = row.get("Y ~ X","")
            model = row.get("Model","")
            stat  = row.get("ADF Min Stat","")
            bp    = row.get("Kırılma Noktası","")
            c5    = row.get("Krit.5%","")
            karar = str(row.get("Karar",""))
            anl   = "Var" in karar
            if anl: sig_count += 1
            try: stat_f = f"{float(stat):.4f}"
            except: stat_f = str(stat)
            sonuc = (
                f"**Kırılmalı eşbütünleşme tespit edildi** (ADF min={stat_f}, Krit.5%={c5}). "
                f"Kırılma noktası: {bp}. Uzun dönem ilişki bu tarihte rejim değişimiyle devam etmektedir."
            ) if anl else (
                f"**Eşbütünleşme tespit edilemedi** (ADF min={stat_f}, Krit.5%={c5}). "
                f"Kırılma noktası {bp} dahil uzun dönem ilişki kanıtlanamadı."
            )
            lines.append(f"- **{pair} / {model}:** {sonuc}")
        lines.append("")

    elif test_name == "ARDL Bounds":
        lines.append("**ARDL Bounds Testi — İstatistiksel Yorum**\n")
        lines.append("> F-istatistiği I(0) alt sınırının altındaysa ilişki yok, I(1) üst sınırının üstündeyse uzun dönem ilişki vardır, aradaysa sonuçsuz bölgedir.\n")
        for _, row in df_res.iterrows():
            total += 1
            y     = row.get("Y (Bağımlı)","")
            x     = row.get("X (Bağımsız)","")
            f     = row.get("F-stat","")
            p     = row.get("p-value","")
            i0    = row.get("CV I(0) 5%","")
            i1    = row.get("CV I(1) 5%","")
            karar = str(row.get("Karar",""))
            try: f_f = f"{float(f):.4f}"
            except: f_f = str(f)
            try: p_f = f"{float(p):.4f}"
            except: p_f = str(p)
            if "Var" in karar:
                sig_count += 1
                sonuc = f"**Uzun dönem ilişki mevcuttur** (F={f_f} > I(1) sınırı={i1}). ARDL uzun dönem katsayıları tahmin edilebilir."
            elif "Yok" in karar:
                sonuc = f"**Uzun dönem ilişki yoktur** (F={f_f} < I(0) sınırı={i0}). Seviyede eşbütünleşme kanıtlanamadı."
            else:
                sonuc = f"**Sonuçsuz bölge** (F={f_f}, I(0)={i0}, I(1)={i1}). Entegrasyon derecesi net belirlenmeden kesin karar verilemez."
            lines.append(f"- **{y} ~ {x}** (p={p_f}): {sonuc}")
        lines.append("")

    # ── Genel özet ──────────────────────────────────────────────
    if total > 0:
        oran = sig_count / total * 100
        lines.append("---")
        lines.append(
            f"**Özet:** {total} testin {sig_count} adedinde (%{oran:.0f}) H₀ reddedildi "
            f"(α = {alpha}). "
        )
        if oran >= 75:
            lines.append("Sonuçlar büyük ölçüde tutarlı ve istatistiksel olarak güçlüdür.")
        elif oran >= 40:
            lines.append("Sonuçlar karma bir tablo ortaya koymaktadır; model spesifikasyonu ve veri kalitesi gözden geçirilmelidir.")
        else:
            lines.append("Hipotezlerin büyük çoğunluğu reddedilememiştir; seri özellikleri veya örneklem büyüklüğü yetersiz olabilir.")

    return "\n".join(lines)


def show_interpretation(test_name: str, df_res: pd.DataFrame):
    """Test sonuçlarını kural tabanlı yorum motoruna gönderir."""
    # Hesaplanamayan ("—", "Hata: …") satırları yorumdan çıkar; sayısal sütunları sayıya çevir
    temiz = df_res.copy()
    p_sutun = [c for c in temiz.columns if str(c).lower().startswith("p-value") or str(c).lower() in ("p", "p-değeri")]
    for c in p_sutun:
        temiz[c] = pd.to_numeric(temiz[c], errors="coerce")
    if p_sutun:
        temiz = temiz[temiz[p_sutun].notna().all(axis=1)]
    for c in temiz.columns:
        if c not in p_sutun and temiz[c].dtype == object:
            sayi = pd.to_numeric(temiz[c], errors="coerce")
            if sayi.notna().all() and len(sayi):
                temiz[c] = sayi
    atlanan = len(df_res) - len(temiz)
    if temiz.empty:
        st.markdown("---")
        st.warning("Bu test seçilen seriler için hesaplanamadı; otomatik yorum üretilemedi. Gözlem sayısını ve gecikme ayarını kontrol edin.")
        return
    try:
        yorum = interpret_results(test_name, temiz, alpha)
    except Exception:
        yorum = "Otomatik yorum bu sonuç tablosu için üretilemedi; tabloyu doğrudan inceleyin."
    if atlanan:
        yorum += f"\n\n_{atlanan} satır hesaplanamadığı için yoruma dahil edilmedi._"
    st.markdown("---")
    st.markdown("#### 📝 İstatistiksel Yorum")
    st.markdown(yorum)
    st.markdown("---")




# ─────────────────────────────────────────
# ZAMaN SERİSİ GRAFİĞİ
# ─────────────────────────────────────────
import plotly.graph_objects as go
import plotly.express as px

PALETTE = ["#CDAE7A", "#3A4D7A", "#81c784", "#f3b235", "#d264c8", "#e67832"]

_chart_counter = {"n": 0}

def _next_key():
    _chart_counter["n"] += 1
    return f"chart_{_chart_counter['n']}"

def show_series_charts(variables: dict, selected: list = None):
    """Seçili veya tüm değişkenler için zaman serisi grafiği gösterir."""
    cols_to_plot = selected if selected else list(variables.keys())
    if not cols_to_plot:
        return
    fig = go.Figure()
    for i, var in enumerate(cols_to_plot):
        s = variables[var].dropna()
        fig.add_trace(go.Scatter(
            x=s.index.astype(str),
            y=s.values,
            name=var,
            line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
            mode="lines",
            hovertemplate=f"<b>{var}</b><br>%{{x}}<br>%{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(
        paper_bgcolor="#0E1526",
        plot_bgcolor="#121B30",
        font=dict(color="#F3F3F4", size=12),
        legend=dict(
            bgcolor="#18223A",
            bordercolor="rgba(176,141,87,0.2)",
            borderwidth=1,
            font=dict(size=11, color="#D6D7DA"),
        ),
        xaxis=dict(
            gridcolor="rgba(176,141,87,0.08)",
            linecolor="rgba(176,141,87,0.2)",
            tickfont=dict(size=10, color="#A4A7AA"),
            title=None,
        ),
        yaxis=dict(
            gridcolor="rgba(176,141,87,0.08)",
            linecolor="rgba(176,141,87,0.2)",
            tickfont=dict(size=10, color="#A4A7AA"),
            title=None,
        ),
        margin=dict(l=48, r=16, t=16, b=40),
        height=280,
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch", key=_next_key())

# ─────────────────────────────────────────
# KORELASYON MATRİSİ
# ─────────────────────────────────────────
def show_correlation_heatmap(variables: dict):
    """Değişkenler arası korelasyon matrisini heatmap olarak gösterir."""
    if len(variables) < 2:
        return
    df_corr = pd.DataFrame(variables).corr().round(3)
    vars_list = list(df_corr.columns)

    fig = go.Figure(data=go.Heatmap(
        z=df_corr.values,
        x=vars_list,
        y=vars_list,
        colorscale=[
            [0.0,  "#0E1526"],
            [0.25, "#1D2A48"],
            [0.5,  "#3A4D7A"],
            [0.75, "#4A5F8F"],
            [1.0,  "#CDAE7A"],
        ],
        zmid=0,
        text=df_corr.values,
        texttemplate="%{text}",
        textfont=dict(size=11, color="#F3F3F4"),
        hovertemplate="%{y} × %{x}<br>Korelasyon: %{z:.3f}<extra></extra>",
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#A4A7AA", size=10),
            outlinecolor="rgba(176,141,87,0.2)",
            outlinewidth=1,
            thickness=12,
        ),
    ))
    fig.update_layout(
        paper_bgcolor="#0E1526",
        plot_bgcolor="#121B30",
        font=dict(color="#F3F3F4", size=11),
        xaxis=dict(tickfont=dict(size=10, color="#A4A7AA"), side="bottom"),
        yaxis=dict(tickfont=dict(size=10, color="#A4A7AA"), autorange="reversed"),
        margin=dict(l=16, r=16, t=16, b=16),
        height=300,
    )
    st.plotly_chart(fig, width="stretch", key=_next_key())


# ─────────────────────────────────────────
# TEST İSTATİSTİĞİ GÖRSELLEŞTİRME
# ─────────────────────────────────────────
def show_test_stat_chart(df_res: pd.DataFrame, test_name: str):
    """
    Test istatistiklerini kritik değer çizgileriyle birlikte bar grafiği olarak gösterir.
    Desteklenen testler: ADF, PP, KPSS, DF-GLS, Granger, Toda-Yamamoto, Hsiao,
                         Engle-Granger, Phillips-Ouliaris, ARDL Bounds
    """
    # Sütun tespiti
    stat_col  = next((c for c in df_res.columns if "İstatistik" in c or "stat" in c.lower() or "Chi2" in c or "F-stat" in c), None)
    crit5_col = next((c for c in df_res.columns if "5%" in c), None)
    crit1_col = next((c for c in df_res.columns if "1%" in c), None)
    label_col = next((c for c in ["Değişken","X → Y","Y ~ X","Y (Bağımlı)"] if c in df_res.columns), None)
    model_col = "Model" if "Model" in df_res.columns else None

    if stat_col is None:
        return

    # Etiket oluştur
    def make_label(row):
        parts = []
        if label_col: parts.append(str(row.get(label_col, "")))
        if model_col: parts.append(str(row.get(model_col, "")))
        return " / ".join(p for p in parts if p and p != "nan") or str(row.name)

    df_plot = df_res.copy()
    df_plot["_label"] = df_plot.apply(make_label, axis=1)

    try:
        df_plot["_stat"] = pd.to_numeric(df_plot[stat_col], errors="coerce")
    except Exception:
        return

    df_plot = df_plot.dropna(subset=["_stat"])
    if df_plot.empty:
        return

    # Karar rengi
    def bar_color(row):
        karar = str(row.get("Karar",""))
        if "🟢" in karar or "Ret" in karar or "Var" in karar:
            return "#3A4D7A"
        elif "🔴" in karar or "Değil" in karar or "Yok" in karar:
            return "#6B6E70"
        return "#4A5F8F"

    colors = [bar_color(row) for _, row in df_plot.iterrows()]

    fig = go.Figure()

    # Bar: test istatistikleri
    fig.add_trace(go.Bar(
        x=df_plot["_label"],
        y=df_plot["_stat"],
        marker_color=colors,
        marker_line_color="rgba(176,141,87,0.3)",
        marker_line_width=1,
        name="Test İstatistiği",
        hovertemplate="%{x}<br>İstatistik: %{y:.4f}<extra></extra>",
    ))

    # Kritik değer çizgileri
    if crit5_col and df_plot[crit5_col].notna().any():
        try:
            cv5 = pd.to_numeric(df_plot[crit5_col], errors="coerce").median()
            fig.add_hline(
                y=cv5,
                line_color="#f3b235",
                line_dash="dash",
                line_width=1.5,
                annotation_text=f"Krit. %5 ({cv5:.3f})",
                annotation_font=dict(color="#f3b235", size=10),
                annotation_position="top right",
            )
        except Exception:
            pass

    if crit1_col and df_plot[crit1_col].notna().any():
        try:
            cv1 = pd.to_numeric(df_plot[crit1_col], errors="coerce").median()
            fig.add_hline(
                y=cv1,
                line_color="#e67832",
                line_dash="dot",
                line_width=1.5,
                annotation_text=f"Krit. %1 ({cv1:.3f})",
                annotation_font=dict(color="#e67832", size=10),
                annotation_position="bottom right",
            )
        except Exception:
            pass

    fig.update_layout(
        paper_bgcolor="#0E1526",
        plot_bgcolor="#121B30",
        font=dict(color="#F3F3F4", size=11),
        xaxis=dict(
            tickfont=dict(size=9, color="#A4A7AA"),
            gridcolor="rgba(176,141,87,0.06)",
            linecolor="rgba(176,141,87,0.15)",
            tickangle=-30,
        ),
        yaxis=dict(
            gridcolor="rgba(176,141,87,0.06)",
            linecolor="rgba(176,141,87,0.15)",
            tickfont=dict(size=10, color="#A4A7AA"),
            title=dict(text="Test İstatistiği", font=dict(size=10, color="#A4A7AA")),
            zeroline=True,
            zerolinecolor="rgba(176,141,87,0.2)",
            zerolinewidth=1,
        ),
        legend=dict(
            bgcolor="#18223A",
            bordercolor="rgba(176,141,87,0.2)",
            borderwidth=1,
            font=dict(size=10, color="#D6D7DA"),
        ),
        margin=dict(l=48, r=16, t=16, b=80),
        height=300,
        bargap=0.3,
    )
    st.plotly_chart(fig, width="stretch", key=_next_key())


warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# SAYFA AYARLARI
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Ekonometrik Test Paketi | Mustafa Sabri Doğruyol",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
tasima_notu(st)

# ─────────────────────────────────────────
# ÖZEL CSS — Site temasına uygun
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ── GENEL ARKAPLAN ── */
.stApp {
    background-color: #0E1526;
    color: #F3F3F4;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background-color: #121B30 !important;
    border-right: 1px solid rgba(176,141,87,0.15);
}
[data-testid="stSidebar"] * {
    color: #F3F3F4 !important;
}
[data-testid="stSidebar"] .stSlider > div > div {
    background: rgba(176,141,87,0.2) !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #18223A !important;
    border-color: rgba(176,141,87,0.3) !important;
}

/* ── TAB STİLİ ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #121B30;
    border-bottom: 1px solid rgba(176,141,87,0.2);
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    color: #A4A7AA !important;
    border: 1px solid transparent;
    border-radius: 4px 4px 0 0;
    padding: 8px 20px;
    font-size: 13px;
    letter-spacing: 0.5px;
}
.stTabs [aria-selected="true"] {
    background-color: #18223A !important;
    color: #CDAE7A !important;
    border-color: rgba(176,141,87,0.3) !important;
    border-bottom-color: #18223A !important;
}

/* ── DATAFRAME / TABLO ── */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(176,141,87,0.2);
    border-radius: 4px;
}
[data-testid="stDataFrame"] table {
    background-color: #121B30 !important;
}
[data-testid="stDataFrame"] th {
    background-color: #18223A !important;
    color: #CDAE7A !important;
    border-bottom: 1px solid rgba(176,141,87,0.3) !important;
    font-size: 12px;
    letter-spacing: 0.5px;
}
[data-testid="stDataFrame"] td {
    color: #F3F3F4 !important;
    background-color: #121B30 !important;
    border-color: rgba(176,141,87,0.1) !important;
    font-size: 13px;
}
[data-testid="stDataFrame"] tr:hover td {
    background-color: #18223A !important;
}

/* ── BUTONLAR ── */
.stButton > button {
    background-color: #3A4D7A;
    color: #F3F3F4;
    border: 1px solid rgba(176,141,87,0.3);
    border-radius: 3px;
    font-size: 12px;
    letter-spacing: 1px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background-color: #CDAE7A;
    color: #0E1526;
    border-color: #CDAE7A;
}

/* ── DOWNLOAD BUTONU ── */
[data-testid="stDownloadButton"] > button {
    background-color: transparent;
    color: #CDAE7A;
    border: 1px solid rgba(176,141,87,0.4);
    border-radius: 3px;
    font-size: 12px;
    letter-spacing: 1px;
}
[data-testid="stDownloadButton"] > button:hover {
    background-color: rgba(176,141,87,0.1);
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background-color: #18223A;
    border: 1px dashed rgba(176,141,87,0.3);
    border-radius: 4px;
}

/* ── SELECT BOX / SLIDER ── */
.stSelectbox > div > div {
    background-color: #18223A !important;
    border-color: rgba(176,141,87,0.3) !important;
    color: #F3F3F4 !important;
}
.stSlider [data-testid="stThumbValue"] {
    color: #CDAE7A !important;
}

/* ── SPINNER ── */
.stSpinner > div {
    border-top-color: #CDAE7A !important;
}

/* ── BAŞLIK & CAPTION ── */
h1, h2, h3, h4 {
    color: #F3F3F4 !important;
    font-weight: 500;
}
.stCaption {
    color: #A4A7AA !important;
}

/* ── MARKDOWN YORUMLAR ── */
.stMarkdown p, .stMarkdown li {
    color: #D6D7DA !important;
    line-height: 1.8;
}
.stMarkdown strong {
    color: #F3F3F4 !important;
}
.stMarkdown blockquote {
    border-left: 3px solid #3A4D7A;
    background: rgba(58,77,122,0.1);
    padding: 8px 16px;
    border-radius: 0 4px 4px 0;
    color: #A4A7AA !important;
}
.stMarkdown code {
    background: #18223A;
    color: #CDAE7A;
    padding: 2px 6px;
    border-radius: 3px;
}
hr {
    border-color: rgba(176,141,87,0.15) !important;
}

/* ── TOOLBAR GİZLE ── */
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }

/* ── INFO / WARNING / ERROR ── */
[data-testid="stAlert"] {
    background-color: #18223A !important;
    border-color: rgba(176,141,87,0.3) !important;
    color: #F3F3F4 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# BAŞLIK ALANI
# ─────────────────────────────────────────
import base64, os

def get_profile_img():
    """Profil fotoğrafını base64 olarak döndürür."""
    img_path = "profil_daire.png"
    if os.path.exists(img_path):
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

_prof_b64 = get_profile_img()
_prof_html = (
    f'<img src="data:image/png;base64,{_prof_b64}" style="' +
    'width:52px;height:52px;border-radius:50%;border:2px solid rgba(176,141,87,0.4);' +
    'object-fit:cover;object-position:center top;">' 
) if _prof_b64 else '<div style="width:52px;height:52px;border-radius:50%;background:#3A4D7A;border:2px solid rgba(176,141,87,0.4);"></div>'

st.markdown(f"""
<div style="
    padding: 32px 0 24px 0;
    border-bottom: 1px solid rgba(176,141,87,0.15);
    margin-bottom: 24px;
">
    <div style="
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 8px;
    ">
        {_prof_html}
        <div>
            <div style="font-size: 22px; font-weight: 600; color: #F3F3F4; letter-spacing: -0.3px;">
                Ekonometrik Test Paketi
            </div>
            <div style="font-size: 12px; color: #A4A7AA; letter-spacing: 2px; text-transform: uppercase; margin-top: 2px;">
                Mustafa Sabri Doğruyol &nbsp;·&nbsp; msabridogruyol.com
            </div>
        </div>
    </div>
    <div style="
        display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap;
    ">
        <span style="font-size:11px; color:#CDAE7A; border:1px solid rgba(176,141,87,0.25);
                     padding:3px 10px; border-radius:2px; letter-spacing:1px;">
            Durağanlık
        </span>
        <span style="font-size:11px; color:#CDAE7A; border:1px solid rgba(176,141,87,0.25);
                     padding:3px 10px; border-radius:2px; letter-spacing:1px;">
            Nedensellik
        </span>
        <span style="font-size:11px; color:#CDAE7A; border:1px solid rgba(176,141,87,0.25);
                     padding:3px 10px; border-radius:2px; letter-spacing:1px;">
            Eşbütünleşme
        </span>
        <span style="font-size:11px; color:#A4A7AA; border:1px solid rgba(176,141,87,0.15);
                     padding:3px 10px; border-radius:2px; letter-spacing:1px;">
            25 Test
        </span>
        <span style="font-size:11px; color:#A4A7AA; border:1px solid rgba(176,141,87,0.15);
                     padding:3px 10px; border-radius:2px; letter-spacing:1px;">
            Otomatik Yorum
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# AYARLAR (sidebar)
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 16px 0 8px 0; border-bottom: 1px solid rgba(176,141,87,0.15); margin-bottom: 16px;">
        <div style="font-size:13px; font-weight:600; color:#F3F3F4; letter-spacing:0.5px;">
            📊 Ekonometrik Test Paketi
        </div>
        <div style="font-size:10px; color:#A4A7AA; letter-spacing:2px; margin-top:3px;">
            MUSTAFA SABRİ DOĞRUYOL
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Test Parametreleri**")
    max_lag = st.slider("Maksimum Gecikme", 1, 20, 12,
                        help="ADF, KPSS ve diğer testler için maksimum gecikme sayısı")
    alpha   = st.selectbox("Anlamlılık Düzeyi (α)", [0.01, 0.05, 0.10], index=1,
                            help="H0 reddedilmesi için eşik p-değeri")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px; color:#6B6E70; line-height:1.8;">
        <div style="color:#CDAE7A; font-size:10px; letter-spacing:2px; margin-bottom:8px;">
            KULLANIM
        </div>
        1. Veri bölümünden dosya yükle, tablo yapıştır ya da örnek veriyi aç<br>
        2. Dönem sütununu ve serileri kontrol et; gerekirse dönüşüm seç<br>
        3. Sekme, test ve değişken seç<br>
        4. ▶ Çalıştır düğmesine bas
    </div>
    """, unsafe_allow_html=True)



# ─────────────────────────────────────────
# VERİ YÜKLEME
# ─────────────────────────────────────────
BICIM = ("Biçim: ilk satır sütun adları; bir sütun dönem (yıl, ay ya da tarih), diğer sütunlar seriler. "
         "Panel verisi için uzun format: birim, dönem ve değişken sütunları. Excel (.xlsx) ve CSV desteklenir; "
         "Türkçe ondalık virgül otomatik tanınır.")
with st.container(border=True):
    VERI = veri_paneli(st, "eko", ornek_veri, BICIM)
if VERI is None:
    st.markdown("**Ekonometrik Test Paketi**, zaman serisi ve panel verinizde durağanlık, nedensellik, eşbütünleşme ve tahmin "
                "testlerini çalıştırır ve sonuçları otomatik olarak yorumlar. Başlamak için yukarıdan bir dosya yükleyin ya da örnek veriyi açın.")
    st.button("Örnek veriyle dene", key="ornek_ana", type="primary",
              on_click=lambda: st.session_state.update(veri_kaynak="Örnek veri"))
    st.markdown(alt_bilgi_html(), unsafe_allow_html=True)
    st.stop()

df_raw = VERI["df"]
VERI_ADI = VERI["ad"]
PANEL = VERI["panel"]
if df_raw.dropna(how="all").shape[0] < 8:
    st.error("Analiz için en az 8 gözlem gerekir.")
    st.stop()
st.markdown("#### 4 · Analiz")

VARIABLES = {col: df_raw[col] for col in df_raw.columns}
VAR_NAMES = list(VARIABLES.keys())

with st.sidebar:
    st.markdown("---")
    st.markdown(f"**Veri:** {VERI_ADI}")
    st.markdown(f"**Gözlem:** {len(df_raw)}  ·  **Seri:** {len(VAR_NAMES)}" + (f"  ·  **Birim:** {len(PANEL['birimler'])}" if PANEL else ""))

# ─────────────────────────────────────────
# YARDIMCI: KARAR
# ─────────────────────────────────────────
def karar_badge(p, reverse=False):
    if reverse:
        return "🔴 Durağan Değil" if p < alpha else "🟢 Durağan"
    return "🟢 Ret (Anlamlı)" if p <= alpha else "🔴 Red Edilemedi"

def karar_badge_coint(p):
    return "🟢 Ret (Eşbütünleşme Var)" if p <= alpha else "🔴 Red Edilemedi"

def entegrasyon(series, fn):
    for d, s in enumerate([series, series.diff().dropna(), series.diff().diff().dropna()]):
        try:
            if fn(s) <= alpha: return f"I({d})"
        except: pass
    return "I(?)"

def get_integration_order(series):
    from statsmodels.tsa.stattools import adfuller
    for d, s in enumerate([series, series.diff().dropna(), series.diff().diff().dropna()]):
        try:
            _, p, _, _, _, _ = adfuller(s.dropna(), autolag="AIC", regression="c")
            if p <= alpha: return d
        except: pass
    return 2

def p_yaz(p):
    try:
        p = float(p)
    except Exception:
        return str(p)
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}"


def yorum_goster(baslik, satirlar, not_=None):
    st.markdown("---")
    st.markdown("#### 📝 İstatistiksel Yorum")
    metin = f"**{baslik}**\n\n" + "\n".join(f"- {s}" for s in satirlar)
    if not_:
        metin += f"\n\n_{not_}_"
    st.markdown(metin)
    st.markdown("---")


@st.cache_data(show_spinner=False)
def fadf_onbellek(degerler, k, det, pmax):
    return E.fadf(np.array(degerler), k, det, pmax, tekrar=600)


@st.cache_data(show_spinner=False)
def fkpss_onbellek(degerler, k, det):
    return E.fkpss(np.array(degerler), k, det, tekrar=600)


# ─────────────────────────────────────────
# EXCEL EXPORT
# ─────────────────────────────────────────
def df_to_excel(results_dict: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        wb = writer.book
        fmt_header = wb.add_format({"bold": True, "bg_color": "#1F4E79", "font_color": "white", "border": 1})
        fmt_green  = wb.add_format({"bg_color": "#E2EFDA", "border": 1})
        fmt_red    = wb.add_format({"bg_color": "#FCE4D6", "border": 1})
        fmt_normal = wb.add_format({"border": 1})
        fmt_title  = wb.add_format({"bold": True, "font_size": 12, "font_color": "#1F4E79"})

        for sheet_name, df in results_dict.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False, startrow=1)
            ws = writer.sheets[safe_name]
            ws.write(0, 0, sheet_name, fmt_title)
            for col_num, col in enumerate(df.columns):
                ws.write(1, col_num, col, fmt_header)
                ws.set_column(col_num, col_num, max(len(str(col)) + 4, 14))
            for row_num in range(len(df)):
                karar_val = str(df.iloc[row_num].get("Karar", ""))
                fmt = fmt_green if "Ret" in karar_val or "Var" in karar_val or "Durağan" in karar_val and "Değil" not in karar_val else fmt_red if "Değil" in karar_val or "Edilemedi" in karar_val else fmt_normal
                for col_num in range(len(df.columns)):
                    ws.write(row_num + 2, col_num, df.iloc[row_num, col_num], fmt)
    return buf.getvalue()

# ─────────────────────────────────────────
# KATEGORİ SEKMELERİ
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📐 Durağanlık", "🔗 Nedensellik", "⚖️ Eşbütünleşme", "📈 Tahmin Modelleri", "🗂️ Panel Veri"])

# ═══════════════════════════════════════════════════════
# TAB 1: DURAĞANLIK
# ═══════════════════════════════════════════════════════
with tab1:
    from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews

    test_d = st.selectbox("Test Seç", ["ADF", "PP", "KPSS", "DF-GLS", "Zivot-Andrews", "Fourier FADF/FKPSS"], key="dur_test")
    if test_d == "Fourier FADF/FKPSS":
        fourier_k_d = st.slider("Fourier Frekans Sayısı (k)", 1, 5, 1, key="fk_dur")
    run_d  = st.button("▶ Testi Çalıştır", key="run_dur")

    if run_d:
        results_export = {}
        show_series_charts(VARIABLES)

        if test_d == "ADF":
            rows = []
            with st.spinner("ADF hesaplanıyor..."):
                for var, s in VARIABLES.items():
                    for model, reg in [("Sabit", "c"), ("Sabit+Trend", "ct")]:
                        stat, p, lag, n_obs, crit, _ = adfuller(s.dropna(), maxlag=E.gecikme_ust(len(s.dropna()), max_lag), autolag="AIC", regression=reg)
                        rows.append({"Değişken": var, "Model": model,
                                     "İstatistik": round(stat,4), "p-value": round(p,4),
                                     "n": n_obs, "Optimal Lag": lag,
                                     "Krit.1%": round(crit["1%"],3), "Krit.5%": round(crit["5%"],3),
                                     "Krit.10%": round(crit["10%"],3), "Karar": karar_badge(p)})
            df_res = pd.DataFrame(rows)
            st.subheader("ADF — Augmented Dickey-Fuller")
            st.caption(f"H0: Birim kök vardır  |  Gecikme: AIC  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "ADF")
            show_interpretation("ADF", df_res)
            # Entegrasyon özeti
            io_rows = []
            for var, s in VARIABLES.items():
                deg = entegrasyon(s, lambda x: adfuller(x, autolag="AIC", regression="c")[1])
                io_rows.append({"Değişken": var, "Entegrasyon Derecesi": deg})
            st.subheader("Entegrasyon Derecesi Özeti")
            st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)
            results_export["ADF"] = df_res
            results_export["ADF_Entegrasyon"] = pd.DataFrame(io_rows)

        elif test_d == "PP":
            try:
                from arch.unitroot import PhillipsPerron
                rows = []
                with st.spinner("PP hesaplanıyor..."):
                    for var, s in VARIABLES.items():
                        for model, trend in [("Sabit", "c"), ("Sabit+Trend", "ct")]:
                            pp = PhillipsPerron(s.dropna(), trend=trend)  # Newey-West bant genişliği otomatik
                            rows.append({"Değişken": var, "Model": model,
                                         "İstatistik": round(pp.stat,4), "p-value": round(pp.pvalue,4),
                                         "n": pp.nobs, "Bant": pp.lags,
                                         "Krit.1%": round(pp.critical_values["1%"],3),
                                         "Krit.5%": round(pp.critical_values["5%"],3),
                                         "Krit.10%": round(pp.critical_values["10%"],3),
                                         "Karar": karar_badge(pp.pvalue)})
                df_res = pd.DataFrame(rows)
                st.subheader("PP — Phillips-Perron")
                st.caption(f"H0: Birim kök vardır  |  Kernel: Bartlett-Newey-West  |  α = {alpha}")
                st.dataframe(df_res, width="stretch", hide_index=True)
                show_test_stat_chart(df_res, "PP")
                show_interpretation("PP", df_res)
                results_export["PP"] = df_res
            except ImportError:
                st.error("PP için `arch` kütüphanesi gerekli: `python.exe -m pip install arch`")

        elif test_d == "KPSS":
            rows = []
            with st.spinner("KPSS hesaplanıyor..."):
                for var, s in VARIABLES.items():
                    for model, reg in [("Sabit", "c"), ("Sabit+Trend", "ct")]:
                        stat, p, lag, crit = kpss(s.dropna(), regression=reg, nlags="auto")
                        rows.append({"Değişken": var, "Model": model,
                                     "İstatistik": round(stat,4), "p-value": round(p,4),
                                     "n": len(s.dropna()), "Lag": lag,
                                     "Krit.1%": round(crit["1%"],3), "Krit.5%": round(crit["5%"],3),
                                     "Krit.10%": round(crit["10%"],3),
                                     "Karar": karar_badge(p, reverse=True)})
            df_res = pd.DataFrame(rows)
            st.subheader("KPSS — Kwiatkowski-Phillips-Schmidt-Shin")
            st.caption(f"H0: Seri DURAĞANDIR (ADF'nin tersi)  |  α = {alpha}")
            st.info("⚠️ KPSS'de H0 tersine çevrilmiştir: p < α → Durağan Değil")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "KPSS")
            show_interpretation("KPSS", df_res)
            results_export["KPSS"] = df_res

        elif test_d == "DF-GLS":
            try:
                from arch.unitroot import DFGLS
                rows = []
                with st.spinner("DF-GLS hesaplanıyor..."):
                    for var, s in VARIABLES.items():
                        for model, trend in [("Sabit", "c"), ("Sabit+Trend", "ct")]:
                            d = DFGLS(s.dropna(), trend=trend, max_lags=E.gecikme_ust(len(s.dropna()), max_lag))
                            rows.append({"Değişken": var, "Model": model,
                                         "İstatistik": round(d.stat,4), "p-value": round(d.pvalue,4),
                                         "n": d.nobs, "Optimal Lag": d.lags,
                                         "Krit.1%": round(d.critical_values["1%"],3),
                                         "Krit.5%": round(d.critical_values["5%"],3),
                                         "Krit.10%": round(d.critical_values["10%"],3),
                                         "Karar": karar_badge(d.pvalue)})
                df_res = pd.DataFrame(rows)
                st.subheader("DF-GLS — Elliott, Rothenberg & Stock (1996)")
                st.caption(f"H0: Birim kök vardır  |  GLS detrending  |  α = {alpha}")
                st.dataframe(df_res, width="stretch", hide_index=True)
                show_test_stat_chart(df_res, "DF-GLS")
                show_interpretation("DF-GLS", df_res)
                results_export["DF-GLS"] = df_res
            except ImportError:
                st.error("DF-GLS için `arch` kütüphanesi gerekli.")

        elif test_d == "Zivot-Andrews":
            rows = []
            with st.spinner("Zivot-Andrews hesaplanıyor (yavaş olabilir)..."):
                for var, s in VARIABLES.items():
                    for model, reg in [("Sabit Kırılma","c"),("Trend Kırılma","t"),("Her İkisi","ct")]:
                        try:
                            stat, p, crit, _, bp = zivot_andrews(s.dropna(), maxlag=E.gecikme_ust(len(s.dropna()), max_lag), regression=reg)  # (istatistik, p, kritik değerler, gecikme, kırılma indeksi)
                            try: bp_l = str(s.dropna().index[bp])[:10]
                            except: bp_l = str(bp)
                            rows.append({"Değişken": var, "Model": model,
                                         "İstatistik": round(stat,4), "p-value": round(p,4),
                                         "n": len(s.dropna()), "Kırılma Noktası": bp_l,
                                         "Krit.1%": round(crit["1%"],3),
                                         "Krit.5%": round(crit["5%"],3),
                                         "Krit.10%": round(crit["10%"],3),
                                         "Karar": karar_badge(p)})
                        except Exception as e:
                            rows.append({"Değişken": var, "Model": model, "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Zivot-Andrews (1992) — Yapısal Kırılmalı")
            st.caption(f"H0: Birim kök vardır  |  Kırılma tarihi endojen  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Zivot-Andrews")
            show_interpretation("Zivot-Andrews", df_res)
            results_export["Zivot-Andrews"] = df_res

        elif test_d == "Fourier FADF/FKPSS":
            rows_fadf, rows_fkpss = [], []
            with st.spinner("Fourier testleri hesaplanıyor; kritik değerler Monte Carlo simülasyonuyla üretiliyor (her seri birkaç saniye sürebilir)..."):
                for var, s in VARIABLES.items():
                    deg = tuple(s.dropna().values.tolist())
                    for model, det in [("Sabit", "c"), ("Sabit+Trend", "ct")]:
                        try:
                            r = fadf_onbellek(deg, fourier_k_d, det, max_lag)
                            rows_fadf.append({"Değişken": var, "Model": model, "k": fourier_k_d,
                                "İstatistik": round(r["stat"], 4), "p-value": round(r["p"], 4), "Gecikme": r["gecikme"], "n": r["n"],
                                "Krit.1%": round(r["kritik"]["1%"], 3), "Krit.5%": round(r["kritik"]["5%"], 3), "Krit.10%": round(r["kritik"]["10%"], 3),
                                "Fourier F": round(r["F"], 4), "F p-value": round(r["F_p"], 4), "Karar": karar_badge(r["p"])})
                        except Exception as e:
                            rows_fadf.append({"Değişken": var, "Model": model, "Karar": f"Hata: {e}"})
                        try:
                            r2 = fkpss_onbellek(deg, fourier_k_d, det)
                            rows_fkpss.append({"Değişken": var, "Model": model, "k": fourier_k_d,
                                "İstatistik": round(r2["stat"], 4), "p-value": round(r2["p"], 4), "Bant": r2["bant"], "n": r2["n"],
                                "Krit.1%": round(r2["kritik"]["1%"], 4), "Krit.5%": round(r2["kritik"]["5%"], 4), "Krit.10%": round(r2["kritik"]["10%"], 4),
                                "Karar": karar_badge(r2["p"], reverse=True)})
                        except Exception as e:
                            rows_fkpss.append({"Değişken": var, "Model": model, "Karar": f"Hata: {e}"})
            df_fadf, df_fkpss = pd.DataFrame(rows_fadf), pd.DataFrame(rows_fkpss)
            st.subheader(f"Fourier ADF — Enders & Lee (2012), k = {fourier_k_d}")
            st.caption(f"H0: Birim kök vardır (yumuşak kırılmalar Fourier terimleriyle modellenir)  |  Kritik değerler ve p: Monte Carlo (600 tekrar, verinin gözlem sayısı ve gecikme seçimiyle)  |  α = {alpha}")
            st.dataframe(df_fadf, width="stretch", hide_index=True)
            show_test_stat_chart(df_fadf, "ADF")
            sat = []
            for _, r in df_fadf.iterrows():
                if pd.isna(r.get("p-value")):
                    continue
                dur = "durağandır" if r["p-value"] <= alpha else "birim kök içerir (durağan değildir)"
                fk = ("Fourier terimleri anlamlı (F p = " + p_yaz(r["F p-value"]) + "); yumuşak kırılmalı model uygundur." if r["F p-value"] <= alpha
                      else "Fourier terimleri anlamlı değil (F p = " + p_yaz(r["F p-value"]) + "); standart ADF testi tercih edilmelidir.")
                sat.append(f"**{r['Değişken']} / {r['Model']}:** t = {r['İstatistik']:.4f}, p = {p_yaz(r['p-value'])}. Seri {dur}. {fk}")
            yorum_goster("Fourier ADF Testi", sat)
            st.subheader(f"Fourier KPSS — Becker, Enders & Lee (2006), k = {fourier_k_d}")
            st.caption(f"H0: Seri (yumuşak kırılmalar etrafında) durağandır  |  Büyük değerler H0'ı reddeder  |  α = {alpha}")
            st.dataframe(df_fkpss, width="stretch", hide_index=True)
            sat = []
            for _, r in df_fkpss.iterrows():
                if pd.isna(r.get("p-value")):
                    continue
                sat.append(f"**{r['Değişken']} / {r['Model']}:** istatistik = {r['İstatistik']:.4f}, p = {p_yaz(r['p-value'])}. "
                           + ("H₀ reddedilemedi; seri durağandır." if r["p-value"] > alpha else "H₀ reddedildi; seri durağan değildir."))
            yorum_goster("Fourier KPSS Testi", sat, "Fourier ADF ve Fourier KPSS aynı sonucu verdiğinde karar daha güvenilirdir.")
            results_export["FADF"] = df_fadf
            results_export["FKPSS"] = df_fkpss

        if results_export:
            excel_bytes = df_to_excel(results_export)
            st.download_button("⬇️ Excel'e Aktar", data=excel_bytes,
                               file_name=f"duraganlık_{test_d}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ═══════════════════════════════════════════════════════
# TAB 2: NEDENSELLİK
# ═══════════════════════════════════════════════════════
with tab2:
    from statsmodels.tsa.stattools import adfuller, grangercausalitytests, coint
    from statsmodels.tsa.vector_ar.var_model import VAR
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant

    test_n = st.selectbox("Test Seç", ["Granger", "Toda-Yamamoto", "Hsiao", "Engle-Granger ECM", "Breitung-Candelon"], key="ned_test")

    col1, col2 = st.columns(2)
    with col1:
        x_sec = st.selectbox("X (Bağımsız)", ["Tüm çiftler"] + VAR_NAMES, key="x_ned")
    with col2:
        y_opts = [v for v in VAR_NAMES if v != x_sec] if x_sec != "Tüm çiftler" else VAR_NAMES
        y_sec = st.selectbox("Y (Bağımlı)", ["Tüm çiftler"] + VAR_NAMES if x_sec == "Tüm çiftler" else y_opts, key="y_ned")

    if x_sec == "Tüm çiftler":
        pairs = list(permutations(VAR_NAMES, 2))
    else:
        pairs = [(x_sec, y_sec)]

    c_a, c_b = st.columns([3, 2])
    with c_a:
        fark_al = st.checkbox("Durağan olmayan serilerin farkını otomatik al (Granger ve Breitung-Candelon için)", value=True, key="ned_fark",
                              help="Granger testi durağan seriler gerektirir. Seri ADF testine göre durağan değilse birinci farkı kullanılır. Toda-Yamamoto ve ECM bu seçenekten etkilenmez.")
    with c_b:
        kriter = st.radio("Gecikme seçimi", ["AIC", "BIC"], horizontal=True, key="ned_kriter")
    run_n = st.button("▶ Testi Çalıştır", key="run_ned")

    if run_n:
        results_export = {}

        if test_n == "Granger":
            rows = []
            with st.spinner("Granger hesaplanıyor..."):
                for x_name, y_name in pairs:
                    try:
                        d, fark = E.hazirla_cift(VARIABLES[y_name], VARIABLES[x_name], alpha, fark_al)
                        F, p, lag, df1, df2 = E.granger(d["y"], d["x"], max_lag, kriter.lower())
                        kul = ", ".join(("Δ" if c in fark else "") + (y_name if c == "y" else x_name) for c in ["y", "x"])
                        rows.append({"X → Y": f"{x_name} → {y_name}", "Kullanılan (Y, X)": kul, "Gecikme": lag,
                                     "F-stat": round(F, 4), "p-value": round(p, 4), "sd": f"({df1}, {df2})", "Karar": karar_badge(p)})
                    except Exception as e:
                        rows.append({"X → Y": f"{x_name} → {y_name}", "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Granger Nedensellik Testi")
            st.caption(f"H0: X, Y'nin Granger nedeni değildir  |  Gecikme: {kriter} ile VAR üzerinden  |  α = {alpha}")
            if not fark_al:
                st.warning("Durağan olmayan serilerde Granger testi yanıltıcı sonuç verebilir. Fark alma seçeneğini açın ya da Toda-Yamamoto testini kullanın.")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Granger")
            show_interpretation("Granger", df_res)
            results_export["Granger"] = df_res

        elif test_n == "Toda-Yamamoto":
            rows = []
            with st.spinner("Toda-Yamamoto hesaplanıyor..."):
                for x_name, y_name in pairs:
                    x = VARIABLES[x_name]; y = VARIABLES[y_name]
                    d_max = max(get_integration_order(x), get_integration_order(y))
                    data = pd.concat([y, x], axis=1).dropna()
                    try:
                        model = VAR(data)
                        p_opt = max(1, model.select_order(maxlags=min(max_lag, 8)).aic)
                        chi2, wp, _ = toda_yamamoto_test(data.iloc[:, 0], data.iloc[:, 1], p_opt, d_max)
                    except Exception:
                        chi2, wp = np.nan, np.nan
                    rows.append({"X → Y": f"{x_name} → {y_name}", "p_opt": p_opt, "d_max": d_max,
                                 "Chi2": round(chi2,4) if not np.isnan(chi2) else "—",
                                 "p-value": round(wp,4) if not np.isnan(wp) else "—",
                                 "Karar": karar_badge(wp) if not np.isnan(wp) else "—"})
            df_res = pd.DataFrame(rows)
            st.subheader("Toda-Yamamoto Nedensellik Testi")
            st.caption(f"H0: X, Y'nin Granger nedeni değildir  |  Entegrasyondan bağımsız  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Toda-Yamamoto")
            show_interpretation("Toda-Yamamoto", df_res)
            results_export["Toda-Yamamoto"] = df_res

        elif test_n == "Hsiao":
            rows = []
            with st.spinner("Hsiao hesaplanıyor..."):
                for x_name, y_name in pairs:
                    x = VARIABLES[x_name]; y = VARIABLES[y_name]
                    data = pd.concat([y, x], axis=1).dropna()
                    try:
                        f, p, m_s, best_m = hsiao_test(data.iloc[:, 0], data.iloc[:, 1], max_lag)
                        df1, df2 = best_m, 0
                    except Exception:
                        f, p, m_s, best_m, df1, df2 = np.nan, np.nan, 0, 0, 0, 0
                    rows.append({"X → Y": f"{x_name} → {y_name}", "Y gecikmesi (m*)": m_s, "Optimal Lag": best_m,
                                 "F-stat": round(f,4) if not np.isnan(f) else "—",
                                 "p-value": round(p,4) if not np.isnan(p) else "—",
                                 "Karar": karar_badge(p) if not np.isnan(p) else "—"})
            df_res = pd.DataFrame(rows)
            st.subheader("Hsiao Nedensellik Testi")
            st.caption(f"H0: X, Y'nin Granger nedeni değildir  |  Hsiao iki aşamalı AIC: önce Y, sonra X gecikmesi  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Hsiao")
            show_interpretation("Hsiao", df_res)
            results_export["Hsiao"] = df_res

        elif test_n == "Engle-Granger ECM":
            rows, sat = [], []
            with st.spinner("ECM nedensellik hesaplanıyor..."):
                for x_name, y_name in pairs:
                    try:
                        r = E.ecm_nedensellik(VARIABLES[y_name], VARIABLES[x_name], max_lag)
                        uzun = r["lambda"] < 0 and r["p_uzun"] <= alpha
                        kisa = r["p_kisa"] <= alpha
                        rows.append({"X → Y": f"{x_name} → {y_name}", "Eşbütünleşme p (EG)": round(r["p_coint"], 4), "Gecikme": r["gecikme"],
                                     "λ (ECT)": round(r["lambda"], 4), "t (ECT)": round(r["t"], 4), "p (uzun dönem)": round(r["p_uzun"], 4),
                                     "F (kısa dönem)": round(r["F_kisa"], 4), "p (kısa dönem)": round(r["p_kisa"], 4), "n": r["n"],
                                     "Uzun dönem": "🟢 Var" if uzun else "🔴 Yok", "Kısa dönem": "🟢 Var" if kisa else "🔴 Yok"})
                        cumle = f"**{x_name} → {y_name}:** hata düzeltme katsayısı λ = {r['lambda']:.4f} (p = {p_yaz(r['p_uzun'])}). "
                        if uzun:
                            cumle += f"Katsayı negatif ve anlamlı: uzun dönemde {x_name}'den {y_name}'ye nedensellik vardır; dengeden sapmaların her dönem yaklaşık %{min(100, abs(r['lambda']) * 100):.0f} kadarı düzeltilir. "
                        elif r["lambda"] >= 0:
                            cumle += "Katsayı negatif değil; dengeye dönüş mekanizması yoktur, uzun dönem nedensellik desteklenmez. "
                        else:
                            cumle += "Katsayı anlamlı değil; uzun dönem nedensellik bulunamadı. "
                        cumle += f"Kısa dönemde gecikmeli Δ{x_name} terimleri {'ortak olarak anlamlıdır (F p = ' + p_yaz(r['p_kisa']) + ')' if kisa else 'anlamlı değildir (F p = ' + p_yaz(r['p_kisa']) + ')'}."
                        if r["p_coint"] > alpha:
                            cumle += " Not: Engle-Granger testine göre seriler eşbütünleşik değil; ECM yorumu bu durumda geçerli değildir."
                        sat.append(cumle)
                    except Exception as e:
                        rows.append({"X → Y": f"{x_name} → {y_name}", "Uzun dönem": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Engle-Granger Hata Düzeltme Modeli ile Nedensellik")
            st.caption(f"ΔY_t = c + λ·ECT_(t-1) + Σ γ·ΔY_(t-i) + Σ θ·ΔX_(t-i) + e  |  Uzun dönem: λ < 0 ve anlamlı  |  Kısa dönem: θ'lar ortak olarak anlamlı  |  Gecikme: AIC  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            yorum_goster("Hata Düzeltme Modeli ile Nedensellik", sat)
            results_export["ECM_Nedensellik"] = df_res

        elif test_n == "Breitung-Candelon":
            secilen = [("Uzun dönem", np.pi / 6), ("Orta dönem", np.pi / 4), ("Kısa dönem", np.pi / 2), ("Çok kısa dönem", 2 * np.pi / 3)]
            izgara = np.linspace(0.05, np.pi - 0.05, 80)
            rows, egriler, sat = [], [], []
            with st.spinner("Breitung-Candelon hesaplanıyor..."):
                for x_name, y_name in pairs:
                    try:
                        d, fark = E.hazirla_cift(VARIABLES[y_name], VARIABLES[x_name], alpha, fark_al)
                        p_lag = max(3, E.var_gecikme(d, E.gecikme_ust(len(d), max_lag), kriter.lower()))
                        for (ad_f, w), (_, F, pv, q, sd) in zip(secilen, E.breitung_candelon(d["y"], d["x"], p_lag, [w for _, w in secilen])):
                            rows.append({"X → Y": f"{x_name} → {y_name}", "Frekans": f"{ad_f} (ω = {w:.3f}, ≈{2 * np.pi / w:.0f} dönem)",
                                         "F": round(F, 4), "p-value": round(pv, 4), "sd": f"({q}, {sd})", "Gecikme": p_lag,
                                         "Seri": ", ".join(("Δ" if c in fark else "") + (y_name if c == "y" else x_name) for c in ["y", "x"]),
                                         "Karar": karar_badge(pv)})
                        egriler.append((f"{x_name} → {y_name}", [r[2] for r in E.breitung_candelon(d["y"], d["x"], p_lag, izgara)]))
                        anl = [ad_f.lower() for (ad_f, w), r in zip(secilen, E.breitung_candelon(d["y"], d["x"], p_lag, [w for _, w in secilen])) if r[2] <= alpha]
                        sat.append(f"**{x_name} → {y_name}:** " + (f"nedensellik {', '.join(anl)} frekanslarında anlamlıdır." if anl else "incelenen frekansların hiçbirinde anlamlı nedensellik bulunamadı."))
                    except Exception as e:
                        rows.append({"X → Y": f"{x_name} → {y_name}", "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Breitung-Candelon (2006) Frekans Alanında Nedensellik")
            st.caption(f"H0: ω frekansında X, Y'nin nedeni değildir (Σβₖcos(kω) = Σβₖsin(kω) = 0)  |  Gecikme ≥ 3, {kriter}  |  Periyot = 2π/ω  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            if egriler:
                fig = go.Figure()
                for i, (ad_c, pv) in enumerate(egriler[:6]):
                    fig.add_trace(go.Scatter(x=izgara, y=pv, name=ad_c, line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
                fig.add_hline(y=alpha, line_color="#f3b235", line_dash="dash", annotation_text=f"α = {alpha}")
                fig.update_layout(paper_bgcolor="#0E1526", plot_bgcolor="#121B30", font=dict(color="#F3F3F4", size=11), height=320,
                                  xaxis=dict(title="Frekans ω (sol: uzun dönem, sağ: kısa dönem)", gridcolor="rgba(176,141,87,0.06)"),
                                  yaxis=dict(title="p-değeri", range=[0, 1], gridcolor="rgba(176,141,87,0.06)"),
                                  legend=dict(bgcolor="#18223A"), margin=dict(l=48, r=16, t=16, b=48))
                st.plotly_chart(fig, width="stretch", key=_next_key())
            yorum_goster("Frekans Alanında Nedensellik", sat, "Eğrinin α çizgisinin altında kaldığı frekanslarda nedensellik anlamlıdır.")
            results_export["Breitung-Candelon"] = df_res

        if results_export:
            excel_bytes = df_to_excel(results_export)
            st.download_button("⬇️ Excel'e Aktar", data=excel_bytes,
                               file_name=f"nedensellik_{test_n}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ═══════════════════════════════════════════════════════
# TAB 3: EŞBÜTÜNLEŞme
# ═══════════════════════════════════════════════════════
with tab3:
    from statsmodels.tsa.stattools import coint, adfuller
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant

    test_e = st.selectbox("Test Seç", ["Engle-Granger", "Johansen", "Phillips-Ouliaris", "Gregory-Hansen", "ARDL Bounds"], key="esb_test")

    if test_e == "Johansen":
        selected_vars = st.multiselect("Değişkenleri Seç (en az 2)", VAR_NAMES, default=VAR_NAMES)
        joh_det_ad = st.selectbox("Deterministik terim", ["Sabit (kısıtsız)", "Sabit yok", "Sabit ve doğrusal trend"], key="joh_det")
    else:
        col1, col2 = st.columns(2)
        with col1:
            x_esb = st.selectbox("X (Bağımsız)", ["Tüm çiftler"] + VAR_NAMES, key="x_esb")
        with col2:
            y_esb_opts = [v for v in VAR_NAMES if v != x_esb] if x_esb != "Tüm çiftler" else VAR_NAMES
            y_esb = st.selectbox("Y (Bağımlı)", ["Tüm çiftler"] + VAR_NAMES if x_esb == "Tüm çiftler" else y_esb_opts, key="y_esb")
        pairs_e = list(permutations(VAR_NAMES, 2)) if x_esb == "Tüm çiftler" else [(x_esb, y_esb)]

    run_e = st.button("▶ Testi Çalıştır", key="run_esb")

    if run_e:
        results_export = {}

        if test_e == "Engle-Granger":
            rows = []
            with st.spinner("Engle-Granger hesaplanıyor..."):
                for x_name, y_name in pairs_e:
                    x = VARIABLES[x_name]; y = VARIABLES[y_name]
                    try:
                        stat, p, crit = coint(y.dropna(), x.dropna())
                        rows.append({"Y ~ X": f"{y_name} ~ {x_name}",
                                     "İstatistik": round(stat,4), "p-value": round(p,4),
                                     "Krit.1%": round(crit[0],3), "Krit.5%": round(crit[1],3),
                                     "Krit.10%": round(crit[2],3), "Karar": karar_badge_coint(p)})
                    except Exception as e:
                        rows.append({"Y ~ X": f"{y_name} ~ {x_name}", "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Engle-Granger Eşbütünleşme Testi")
            st.caption(f"H0: Eşbütünleşme yoktur (artıklar I(1))  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Engle-Granger Eşbütünleşme")
            show_interpretation("Engle-Granger Eşbütünleşme", df_res)
            results_export["Engle-Granger"] = df_res

        elif test_e == "Johansen":
            if len(selected_vars) < 2:
                st.error("En az 2 değişken seçin.")
            else:
                det = {"Sabit (kısıtsız)": 0, "Sabit yok": -1, "Sabit ve doğrusal trend": 1}[joh_det_ad]
                with st.spinner("Johansen hesaplanıyor..."):
                    try:
                        data = df_raw[selected_vars].dropna()
                        df_res, r_iz, r_mx, k = E.johansen(data, max_lag, det, alpha)
                        st.subheader("Johansen Eşbütünleşme Testi")
                        st.caption(f"H0: Eşbütünleşme rankı en fazla r'dir  |  Deterministik: {joh_det_ad}  |  VAR gecikmesi (AIC) = {k + 1}, fark gecikmesi = {k}  |  α = {alpha}")
                        st.dataframe(df_res, width="stretch", hide_index=True)
                        yorum_goster("Johansen Eşbütünleşme Testi", [
                            f"İz testine göre eşbütünleşme vektörü sayısı: **{r_iz}**.",
                            f"Maksimum özdeğer testine göre: **{r_mx}**.",
                            ("Seriler arasında uzun dönem ilişki vardır; VECM ile modellenebilir." if max(r_iz, r_mx) > 0 else "Seriler arasında eşbütünleşme bulunamadı; farkları alınmış VAR modeli uygundur."),
                        ], "İki test farklı sonuç verirse literatürde genellikle iz testi esas alınır.")
                        results_export["Johansen"] = df_res
                    except Exception as e:
                        st.error(f"Hata: {e}")

        elif test_e == "Phillips-Ouliaris":
            rows, sat = [], []
            with st.spinner("Phillips-Ouliaris hesaplanıyor..."):
                for x_name, y_name in pairs_e:
                    try:
                        stat, p, cv = E.phillips_ouliaris(VARIABLES[y_name], VARIABLES[x_name], "Zt")
                        rows.append({"Y ~ X": f"{y_name} ~ {x_name}", "Zt istatistiği": round(stat, 4), "p-value": round(p, 4),
                                     "Krit.1%": round(cv[1], 3), "Krit.5%": round(cv[5], 3), "Krit.10%": round(cv[10], 3),
                                     "Karar": karar_badge_coint(p)})
                        sat.append(f"**{y_name} ~ {x_name}:** Zt = {stat:.4f}, p = {p_yaz(p)}. " + ("Eşbütünleşme vardır." if p <= alpha else "Eşbütünleşme bulunamadı."))
                    except Exception as e:
                        rows.append({"Y ~ X": f"{y_name} ~ {x_name}", "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Phillips-Ouliaris Eşbütünleşme Testi (Zt)")
            st.caption(f"H0: Eşbütünleşme yoktur  |  Artıklara parametrik olmayan (Newey-West) düzeltme  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            yorum_goster("Phillips-Ouliaris Testi", sat)
            results_export["Phillips-Ouliaris"] = df_res

        elif test_e == "Gregory-Hansen":
            GH_CRIT = {
                "C":   {"1%": -5.13, "5%": -4.61, "10%": -4.34},
                "C/T": {"1%": -5.45, "5%": -4.99, "10%": -4.72},
                "C/S": {"1%": -5.47, "5%": -4.95, "10%": -4.68},
            }
            rows = []
            with st.spinner("Gregory-Hansen hesaplanıyor (yavaş olabilir)..."):
                for x_name, y_name in pairs_e:
                    x = VARIABLES[x_name]; y = VARIABLES[y_name]
                    for model_label in ["C", "C/T", "C/S"]:
                        try:
                            idx = y.dropna().index.intersection(x.dropna().index)
                            y_s = y.loc[idx].values; x_s = x.loc[idx].values
                            T = len(y_s); trim = int(0.15*T)
                            min_stat, min_bp = np.inf, trim
                            for bp in range(trim, T-trim):
                                du = np.zeros(T); du[bp:] = 1
                                if model_label == "C":
                                    X = add_constant(np.column_stack([x_s, du]))
                                elif model_label == "C/T":
                                    X = add_constant(np.column_stack([x_s, du, np.arange(T)]))
                                else:
                                    X = add_constant(np.column_stack([x_s, du, x_s*du]))
                                resid = OLS(y_s, X).fit().resid
                                adf_s = adfuller(resid, maxlag=E.gecikme_ust(T, max_lag), autolag="AIC", regression="n")[0]
                                if adf_s < min_stat: min_stat, min_bp = adf_s, bp
                            crit = GH_CRIT[model_label]
                            k = "🟢 Ret (Kırılmalı Eşbütünleşme Var)" if min_stat < crit[{0.01: "1%", 0.05: "5%", 0.10: "10%"}[alpha]] else "🔴 Red Edilemedi"
                            try: bp_label = str(idx[min_bp])[:10]
                            except: bp_label = str(min_bp)
                            rows.append({"Y ~ X": f"{y_name} ~ {x_name}", "Model": model_label,
                                         "ADF Min Stat": round(min_stat,4), "Kırılma Noktası": bp_label,
                                         "Krit.1%": crit["1%"], "Krit.5%": crit["5%"],
                                         "Krit.10%": crit["10%"], "Karar": k})
                        except Exception as e:
                            rows.append({"Y ~ X": f"{y_name} ~ {x_name}", "Model": model_label, "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("Gregory-Hansen Eşbütünleşme Testi (1996)")
            st.caption(f"H0: Kırılmalı eşbütünleşme yoktur  |  C=sabit | C/T=trend | C/S=rejim  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            show_test_stat_chart(df_res, "Gregory-Hansen")
            show_interpretation("Gregory-Hansen", df_res)
            results_export["Gregory-Hansen"] = df_res

        elif test_e == "ARDL Bounds":
            rows, sat = [], []
            yuzde = {0.10: 90, 0.05: 95, 0.01: 99}[alpha]
            with st.spinner("ARDL sınır testi hesaplanıyor (gecikmeler AIC ile seçiliyor)..."):
                for x_name, y_name in pairs_e:
                    try:
                        r = E.ardl_sinir(VARIABLES[y_name], VARIABLES[x_name], max_lag)
                        alt, ust = r["kritik"][yuzde]
                        if r["p_ust"] <= alpha:
                            k = "🟢 Eşbütünleşme Var"
                        elif r["p_alt"] > alpha:
                            k = "🔴 Eşbütünleşme Yok"
                        else:
                            k = "🟡 Sonuçsuz Bölge"
                        rows.append({"Y (Bağımlı)": y_name, "X (Bağımsız)": x_name, "ARDL(p, q)": f"({r['gecikme'][0]}, {r['gecikme'][1]})",
                                     "F-stat": round(r["F"], 4), f"I(0) sınırı %{yuzde}": round(alt, 3), f"I(1) sınırı %{yuzde}": round(ust, 3),
                                     "p (I(0))": round(r["p_alt"], 4), "p (I(1))": round(r["p_ust"], 4), "Karar": k})
                        sat.append(f"**{y_name} ← {x_name}:** F = {r['F']:.4f}; %{yuzde} sınırları {alt:.3f} – {ust:.3f}. " + {
                            "🟢 Eşbütünleşme Var": "F üst sınırı aşıyor; seriler I(0) ya da I(1) olsa da uzun dönem ilişki vardır.",
                            "🔴 Eşbütünleşme Yok": "F alt sınırın altında; uzun dönem ilişki yoktur.",
                            "🟡 Sonuçsuz Bölge": "F iki sınır arasında; karar için serilerin entegrasyon derecesine bakılmalıdır."}[k])
                    except Exception as e:
                        rows.append({"Y (Bağımlı)": y_name, "X (Bağımsız)": x_name, "Karar": f"Hata: {e}"})
            df_res = pd.DataFrame(rows)
            st.subheader("ARDL Sınır Testi — Pesaran, Shin & Smith (2001)")
            st.caption(f"H0: Seviyede uzun dönem ilişki yoktur  |  Durum III: kısıtsız sabit, trend yok  |  Kritik değer ve p: sonlu örneklem simülasyonu  |  α = {alpha}")
            st.dataframe(df_res, width="stretch", hide_index=True)
            yorum_goster("ARDL Sınır Testi", sat, "ARDL sınır testi, serilerin I(2) olmadığını varsayar.")
            results_export["ARDL_Bounds"] = df_res

        if results_export:
            excel_bytes = df_to_excel(results_export)
            st.download_button("⬇️ Excel'e Aktar", data=excel_bytes,
                               file_name=f"esbütünlesme_{test_e}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ═══════════════════════════════════════════════════════
# TAB 4: TAHMİN MODELLERİ
# ═══════════════════════════════════════════════════════
with tab4:
    st.markdown("**Model Seç**")
    test_t = st.selectbox("Model seç", label_visibility="collapsed", options=[
        "ARIMA / SARIMA",
        "VAR (Vektör Otoregresyon)",
        "VECM (Hata Düzeltme Modeli)",
        "ARCH / GARCH",
    ], key="tah_test")

    if test_t in ("ARIMA / SARIMA",):
        var_arima = st.selectbox("Değişken", VAR_NAMES, key="arima_var")
        col1, col2, col3 = st.columns(3)
        with col1: p_order = st.slider("p (AR)", 0, 5, 1)
        with col2: d_order = st.slider("d (Fark)", 0, 2, 1)
        with col3: q_order = st.slider("q (MA)", 0, 5, 1)
        arima_oto = st.checkbox("p ve q'yu otomatik seç (AIC, 0–3 arası)", value=False, key="arima_oto")
        sarima_on = st.checkbox("SARIMA (Mevsimsel)", value=False)
        if sarima_on:
            col4, col5, col6, col7 = st.columns(4)
            with col4: P_s = st.slider("P", 0, 2, 1)
            with col5: D_s = st.slider("D", 0, 1, 1)
            with col6: Q_s = st.slider("Q", 0, 2, 1)
            with col7: m_s = st.slider("m (Periyot)", 2, 52, 12)
        else:
            P_s, D_s, Q_s, m_s = 0, 0, 0, 0
        forecast_h = st.slider("Öngörü Ufku (dönem)", 1, 36, 12)

    elif test_t == "VAR (Vektör Otoregresyon)":
        selected_var_vars = st.multiselect("Değişkenler (en az 2)", VAR_NAMES, default=VAR_NAMES[:min(3,len(VAR_NAMES))], key="var_vars")
        max_lag_var = st.slider("Maksimum Gecikme", 1, 12, 4, key="var_lag")
        forecast_h_var = st.slider("Öngörü Ufku (dönem)", 1, 24, 8, key="var_fh")

    elif test_t == "VECM (Hata Düzeltme Modeli)":
        selected_vecm_vars = st.multiselect("Değişkenler (en az 2)", VAR_NAMES, default=VAR_NAMES[:min(3,len(VAR_NAMES))], key="vecm_vars")
        vecm_k = st.slider("Gecikme (k)", 1, 8, 2, key="vecm_k")
        vecm_r = st.slider("Koentegrasyon Rankı (r)", 1, max(1,len(VAR_NAMES)-1), 1, key="vecm_r")
        forecast_h_vecm = st.slider("Öngörü Ufku (dönem)", 1, 24, 8, key="vecm_fh")
        if len(selected_vecm_vars) >= 2:
            try:
                from statsmodels.tsa.vector_ar.vecm import select_coint_rank, select_order as vecm_select_order
                _d = df_raw[selected_vecm_vars].dropna()
                _k = max(1, int(vecm_select_order(_d, maxlags=E.gecikme_ust(len(_d), 8), deterministic="ci").aic))
                _r = select_coint_rank(_d, 0, _k, signif=0.05).rank
                st.caption(f"Öneri: gecikme k = {_k} (AIC), eşbütünleşme rankı r = {_r} (Johansen iz testi, %5)." + (" Rank 0 çıktı; VECM yerine farkları alınmış VAR daha uygundur." if _r == 0 else ""))
            except Exception:
                pass

    elif test_t == "ARCH / GARCH":
        var_garch = st.selectbox("Değişken", VAR_NAMES, key="garch_var")
        col1, col2 = st.columns(2)
        garch_tur = st.radio("Seri türü", ["Seviye ya da fiyat (yüzde getiri hesaplanır)", "Zaten getiri ya da değişim (olduğu gibi kullan)"], key="garch_tur")
        with col1: garch_p = st.slider("ARCH terimi sayısı (p)", 1, 3, 1, key="gp")
        with col2: garch_q = st.slider("GARCH terimi sayısı (q)", 1, 3, 1, key="gq")
        garch_dist = st.selectbox("Hata Dağılımı", ["normal","t","skewt"], key="gdist")


    run_t = st.button("▶ Modeli Çalıştır", key="run_tah")

    if run_t:
        results_export = {}

        # ── ARIMA / SARIMA ──
        if test_t == "ARIMA / SARIMA":
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            series = VARIABLES[var_arima].dropna()
            show_series_charts({var_arima: series})
            try:
                with st.spinner("Model tahmin ediliyor..."):
                    if sarima_on:
                        model = SARIMAX(series, order=(p_order,d_order,q_order),
                                        seasonal_order=(P_s,D_s,Q_s,m_s),
                                        enforce_stationarity=False,
                                        enforce_invertibility=False)
                        model_name = f"SARIMA({p_order},{d_order},{q_order})({P_s},{D_s},{Q_s})[{m_s}]"
                    else:
                        if arima_oto:
                            en_iyi = None
                            for pp in range(4):
                                for qq in range(4):
                                    try:
                                        f_ = ARIMA(series, order=(pp, d_order, qq)).fit()
                                        if en_iyi is None or f_.aic < en_iyi[0]:
                                            en_iyi = (f_.aic, pp, qq)
                                    except Exception:
                                        pass
                            if en_iyi:
                                p_order, q_order = en_iyi[1], en_iyi[2]
                        model = ARIMA(series, order=(p_order,d_order,q_order))
                        model_name = f"ARIMA({p_order},{d_order},{q_order})"

                    fit = model.fit()
                    forecast = fit.get_forecast(steps=forecast_h)
                    fc_mean = forecast.predicted_mean
                    fc_ci   = forecast.conf_int()

                # Model özeti
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("AIC", f"{fit.aic:.2f}")
                col2.metric("BIC", f"{fit.bic:.2f}")
                col3.metric("Log-Likelihood", f"{fit.llf:.2f}")
                col4.metric("Model", model_name)

                # Öngörü grafiği
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=series.index.astype(str), y=series.values,
                    name="Gözlem", line=dict(color="#CDAE7A", width=1.5)
                ))
                fc_idx = [str(i) for i in range(len(series), len(series)+forecast_h)]
                fig.add_trace(go.Scatter(
                    x=fc_idx, y=fc_mean.values,
                    name="Öngörü", line=dict(color="#f3b235", width=2, dash="dash")
                ))
                fig.add_trace(go.Scatter(
                    x=fc_idx + fc_idx[::-1],
                    y=list(fc_ci.iloc[:,1].values) + list(fc_ci.iloc[:,0].values[::-1]),
                    fill="toself", fillcolor="rgba(243,178,53,0.1)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="%95 Güven Aralığı"
                ))
                fig.update_layout(
                    paper_bgcolor="#0E1526", plot_bgcolor="#121B30",
                    font=dict(color="#F3F3F4", size=11),
                    xaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=9, color="#A4A7AA")),
                    yaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=10, color="#A4A7AA")),
                    legend=dict(bgcolor="#18223A", bordercolor="rgba(176,141,87,0.2)", borderwidth=1),
                    margin=dict(l=48,r=16,t=16,b=40), height=320,
                )
                st.subheader(f"{model_name} — Öngörü")
                st.plotly_chart(fig, width="stretch", key=_next_key())

                # Artık grafiği
                resid = fit.resid
                fig2 = go.Figure(go.Scatter(
                    x=series.index.astype(str), y=resid.values,
                    mode="lines", line=dict(color="#3A4D7A", width=1),
                    name="Artıklar"
                ))
                fig2.add_hline(y=0, line_color="rgba(176,141,87,0.3)", line_dash="dash")
                fig2.update_layout(
                    paper_bgcolor="#0E1526", plot_bgcolor="#121B30",
                    font=dict(color="#F3F3F4",size=11),
                    xaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=9, color="#A4A7AA")),
                    yaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=10, color="#A4A7AA")),
                    margin=dict(l=48,r=16,t=16,b=40), height=200, title=None
                )
                st.subheader("Artıklar")
                st.plotly_chart(fig2, width="stretch", key=_next_key())

                # Artık tanıları
                from statsmodels.stats.diagnostic import acorr_ljungbox
                r_ = resid.dropna().iloc[max(d_order, 1):]
                lb_lag = max(1, min(10, len(r_) // 5))
                lb_p = float(acorr_ljungbox(r_, lags=[lb_lag], return_df=True)["lb_pvalue"].iloc[0])
                st.markdown(f"**Artık otokorelasyonu (Ljung-Box, {lb_lag} gecikme):** p = {p_yaz(lb_p)}. "
                            + ("Artıklarda anlamlı otokorelasyon yok; model yeterli görünüyor." if lb_p > alpha
                               else "Artıklarda otokorelasyon var; model sırası artırılmalı ya da mevsimsellik eklenmeli."))

                # Öngörü tablosu
                fc_df = pd.DataFrame({
                    "Dönem": range(1, forecast_h+1),
                    "Öngörü": fc_mean.values.round(4),
                    "Alt %95": fc_ci.iloc[:,0].values.round(4),
                    "Üst %95": fc_ci.iloc[:,1].values.round(4),
                })
                st.subheader("Öngörü Tablosu")
                st.dataframe(fc_df, width="stretch", hide_index=True)
                results_export["ARIMA_Öngörü"] = fc_df

            except Exception as e:
                st.error(f"Model hatası: {e}")

        # ── VAR ──
        elif test_t == "VAR (Vektör Otoregresyon)":
            if len(selected_var_vars) < 2:
                st.error("En az 2 değişken seçin.")
            else:
                from statsmodels.tsa.vector_ar.var_model import VAR as VARModel
                data_var = df_raw[selected_var_vars].dropna()
                show_series_charts({v: data_var[v] for v in selected_var_vars})
                try:
                    with st.spinner("VAR modeli tahmin ediliyor..."):
                        model = VARModel(data_var)
                        lag_res = model.select_order(maxlags=max_lag_var)
                        opt_lag = max(1, lag_res.aic)
                        fit = model.fit(opt_lag)
                        forecast = fit.forecast(data_var.values[-opt_lag:], steps=forecast_h_var)
                        fc_df = pd.DataFrame(forecast, columns=selected_var_vars)

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Optimal Lag (AIC)", opt_lag)
                    col2.metric("AIC", f"{fit.aic:.2f}")
                    col3.metric("Değişken Sayısı", len(selected_var_vars))
                    st.markdown("**Kararlılık:** " + ("tüm kökler birim çemberin içinde; model kararlıdır." if fit.is_stable()
                                else "model kararlı değil. Seriler durağan değilse farklarını kullanın ya da eşbütünleşme varsa VECM'i deneyin."))
                    try:
                        w = fit.test_whiteness(nlags=max(opt_lag + 2, 10))
                        st.markdown(f"**Artık otokorelasyonu (Portmanteau, {max(opt_lag + 2, 10)} gecikme):** p = {p_yaz(w.pvalue)}. "
                                    + ("Artıklar beyaz gürültü; gecikme sayısı yeterli." if w.pvalue > alpha else "Artıklarda otokorelasyon var; gecikme sayısını artırmayı deneyin."))
                    except Exception:
                        pass

                    # Öngörü grafiği
                    fig = go.Figure()
                    for i, var in enumerate(selected_var_vars):
                        s = data_var[var]
                        fig.add_trace(go.Scatter(
                            x=s.index.astype(str), y=s.values,
                            name=var, line=dict(color=PALETTE[i % len(PALETTE)], width=1.5)
                        ))
                        fc_idx = [str(j) for j in range(len(s), len(s)+forecast_h_var)]
                        fig.add_trace(go.Scatter(
                            x=fc_idx, y=fc_df[var].values,
                            name=f"{var} (öngörü)",
                            line=dict(color=PALETTE[i % len(PALETTE)], width=2, dash="dash")
                        ))
                    fig.update_layout(
                        paper_bgcolor="#0E1526", plot_bgcolor="#121B30",
                        font=dict(color="#F3F3F4",size=11),
                        legend=dict(bgcolor="#18223A", bordercolor="rgba(176,141,87,0.2)", borderwidth=1, font=dict(size=10)),
                        xaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=9, color="#A4A7AA")),
                        yaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=10, color="#A4A7AA")),
                        margin=dict(l=48,r=16,t=16,b=40), height=320,
                    )
                    st.subheader(f"VAR({opt_lag}) — Öngörü")
                    st.plotly_chart(fig, width="stretch", key=_next_key())
                    st.subheader("Öngörü Tablosu")
                    st.dataframe(fc_df.round(4), width="stretch", hide_index=True)
                    results_export["VAR_Öngörü"] = fc_df.round(4)

                except Exception as e:
                    st.error(f"VAR hatası: {e}")

        # ── VECM ──
        elif test_t == "VECM (Hata Düzeltme Modeli)":
            if len(selected_vecm_vars) < 2:
                st.error("En az 2 değişken seçin.")
            else:
                from statsmodels.tsa.vector_ar.vecm import VECM
                data_vecm = df_raw[selected_vecm_vars].dropna()
                show_series_charts({v: data_vecm[v] for v in selected_vecm_vars})
                try:
                    with st.spinner("VECM tahmin ediliyor..."):
                        model = VECM(data_vecm, k_ar_diff=vecm_k, coint_rank=vecm_r)
                        fit = model.fit()
                        forecast = fit.predict(steps=forecast_h_vecm)
                        fc_df = pd.DataFrame(forecast, columns=selected_vecm_vars)

                    col1, col2 = st.columns(2)
                    col1.metric("Koentegrasyon Rankı", vecm_r)
                    col2.metric("Gecikme (k)", vecm_k)

                    # Hata düzeltme katsayıları
                    alpha_df = pd.DataFrame(
                        fit.alpha,
                        index=selected_vecm_vars,
                        columns=[f"ECT_{i+1}" for i in range(vecm_r)]
                    ).round(4)
                    st.subheader("Hata Düzeltme Katsayıları (α)")
                    st.dataframe(alpha_df, width="stretch")

                    # Öngörü grafiği
                    fig = go.Figure()
                    for i, var in enumerate(selected_vecm_vars):
                        s = data_vecm[var]
                        fig.add_trace(go.Scatter(
                            x=s.index.astype(str), y=s.values,
                            name=var, line=dict(color=PALETTE[i % len(PALETTE)], width=1.5)
                        ))
                        fc_idx = [str(j) for j in range(len(s), len(s)+forecast_h_vecm)]
                        fig.add_trace(go.Scatter(
                            x=fc_idx, y=fc_df[var].values,
                            name=f"{var} (öngörü)",
                            line=dict(color=PALETTE[i % len(PALETTE)], width=2, dash="dash")
                        ))
                    fig.update_layout(
                        paper_bgcolor="#0E1526", plot_bgcolor="#121B30",
                        font=dict(color="#F3F3F4",size=11),
                        legend=dict(bgcolor="#18223A", bordercolor="rgba(176,141,87,0.2)", borderwidth=1, font=dict(size=10)),
                        xaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=9, color="#A4A7AA")),
                        yaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=10, color="#A4A7AA")),
                        margin=dict(l=48,r=16,t=16,b=40), height=320,
                    )
                    st.subheader(f"VECM — Öngörü")
                    st.plotly_chart(fig, width="stretch", key=_next_key())
                    st.dataframe(fc_df.round(4), width="stretch", hide_index=True)
                    results_export["VECM_Öngörü"] = fc_df.round(4)

                except Exception as e:
                    st.error(f"VECM hatası: {e}")

        # ── ARCH / GARCH ──
        elif test_t == "ARCH / GARCH":
            from arch import arch_model
            series = VARIABLES[var_garch].dropna()
            if garch_tur.startswith("Seviye"):
                if (series <= 0).any():
                    st.error("Seride sıfır ya da negatif değer var; yüzde getiri hesaplanamaz. Seri zaten bir değişim oranıysa 'Zaten getiri' seçeneğini kullanın.")
                    st.stop()
                returns = series.pct_change().dropna() * 100
            else:
                returns = series
            show_series_charts({f"{var_garch} ({'getiri %' if garch_tur.startswith('Seviye') else 'seri'})": returns})
            try:
                with st.spinner("GARCH modeli tahmin ediliyor..."):
                    am = arch_model(returns, vol="Garch", p=garch_p, q=garch_q, dist=garch_dist)
                    res = am.fit(disp="off")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("AIC", f"{res.aic:.2f}")
                col2.metric("BIC", f"{res.bic:.2f}")
                col3.metric("Log-Likelihood", f"{res.loglikelihood:.2f}")
                col4.metric("Model", f"GARCH (ARCH={garch_p}, GARCH={garch_q})")
                _a = sum(v for k_, v in res.params.items() if k_.startswith("alpha"))
                _b = sum(v for k_, v in res.params.items() if k_.startswith("beta"))
                st.markdown(f"**Kalıcılık (Σα + Σβ):** {_a + _b:.4f}. " + (
                    f"Şoklar yavaş sönümlenir; yarı ömür ≈ {np.log(0.5) / np.log(_a + _b):.1f} dönem." if 0 < _a + _b < 1
                    else "Değer 1'e eşit ya da büyük; oynaklık süreci durağan değil (IGARCH benzeri), yorumda dikkatli olun."))

                # Koşullu varyans grafiği
                cond_vol = res.conditional_volatility
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=returns.index.astype(str), y=returns.values,
                    name="Getiri", line=dict(color="#CDAE7A", width=1), opacity=0.6
                ))
                fig.add_trace(go.Scatter(
                    x=cond_vol.index.astype(str), y=cond_vol.values,
                    name="Koşullu Volatilite", line=dict(color="#f3b235", width=2),
                    yaxis="y2"
                ))
                fig.update_layout(
                    paper_bgcolor="#0E1526", plot_bgcolor="#121B30",
                    font=dict(color="#F3F3F4",size=11),
                    legend=dict(bgcolor="#18223A", bordercolor="rgba(176,141,87,0.2)", borderwidth=1),
                    xaxis=dict(gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=9, color="#A4A7AA")),
                    yaxis=dict(title="Getiri (%)", gridcolor="rgba(176,141,87,0.06)", tickfont=dict(size=10, color="#CDAE7A")),
                    yaxis2=dict(title="Volatilite", overlaying="y", side="right", tickfont=dict(size=10, color="#f3b235"), gridcolor="rgba(0,0,0,0)"),
                    margin=dict(l=48,r=64,t=16,b=40), height=340,
                )
                st.subheader("GARCH — Koşullu Volatilite")
                st.plotly_chart(fig, width="stretch", key=_next_key())

                # Parametre tablosu
                params_df = pd.DataFrame({
                    "Parametre": res.params.index,
                    "Katsayı": res.params.values.round(6),
                    "Std. Hata": res.std_err.values.round(6),
                    "t-stat": res.tvalues.values.round(4),
                    "p-value": res.pvalues.values.round(4),
                })
                st.subheader("Model Parametreleri")
                st.dataframe(params_df, width="stretch", hide_index=True)
                results_export["GARCH_Parametreler"] = params_df

            except Exception as e:
                st.error(f"GARCH hatası: {e}")


        if results_export:
            excel_bytes = df_to_excel(results_export)
            st.download_button("⬇️ Excel'e Aktar", data=excel_bytes,
                               file_name="tahmin_modelleri.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ═══════════════════════════════════════════════════════
# TAB 5: PANEL VERİ
# ═══════════════════════════════════════════════════════
with tab5:
    @st.cache_data(show_spinner=False)
    def _panel_kok(genis, pmax, det):
        return E.panel_birim_kok(genis, pmax, det, tekrar=400)

    @st.cache_data(show_spinner=False)
    def _panel_esb(uzun, y, x, pmax):
        return E.panel_esbutunlesme(uzun, "birim", y, x, pmax, tekrar=300)

    P = PANEL
    if P is None and st.session_state.get("ornek_panel"):
        _u = ornek_panel().rename(columns={"birim": "birim", "donem": "donem"})
        P = {"uzun": _u, "degiskenler": ["log_uretim", "log_ihracat", "log_fiyat"], "birimler": list(dict.fromkeys(_u["birim"]))}
        st.caption("Örnek panel verisi kullanılıyor (yapay; 8 birim × 35 yıl).")
    if P is None:
        st.info("Panel testleri için veriyi **uzun formatta** yükleyin ve Veri bölümünde **Birim sütunu**nu seçin. "
                "Uzun formatta her satır bir birim ve bir dönemdir; örneğin sütunlar: ulke, yil, uretim, ihracat.")
        st.button("Örnek panel verisiyle dene", key="ornek_panel_btn", on_click=lambda: st.session_state.update(ornek_panel=True))
        genis_sec = st.multiselect("Ya da geniş format: birim olarak kullanılacak sütunlar (yalnızca panel birim kök testi)",
                                   VAR_NAMES, default=[], key="panel_genis",
                                   help="Her sütunun bir birimin aynı değişkene ait serisi olduğu durumda kullanın (ör. sütunlar: Türkiye, Almanya, Fransa).")
    test_p = st.selectbox("Test Seç", ["Panel birim kök (IPS, LLC, Fisher-ADF, Choi)", "Panel eşbütünleşme (Pedroni grup-ADF, Kao)"], key="panel_test")
    if test_p.startswith("Panel birim"):
        c1, c2 = st.columns(2)
        if P is not None:
            var_p = c1.selectbox("Değişken", P["degiskenler"], key="panel_var")
        det_p = c2.radio("Deterministik terim", ["Sabit", "Sabit ve trend"], horizontal=True, key="panel_det")
    elif P is not None:
        c1, c2 = st.columns(2)
        y_p = c1.selectbox("Bağımlı değişken (Y)", P["degiskenler"], key="panel_y")
        x_p = c2.selectbox("Bağımsız değişken (X)", [v for v in P["degiskenler"] if v != y_p], key="panel_x")
    st.caption("Testler birimler arası bağımsızlığı varsayar. IPS, LLC, Pedroni ve Kao p-değerleri, verinin birim sayısı, "
               "gözlem sayıları ve gecikme seçimiyle Monte Carlo simülasyonundan hesaplanır.")
    run_p = st.button("▶ Testi Çalıştır", key="run_panel")

    if run_p:
        results_export = {}
        if test_p.startswith("Panel birim"):
            if P is not None:
                genis = P["uzun"].pivot_table(index="donem", columns="birim", values=var_p, aggfunc="first") if "donem" in P["uzun"] else None
                if genis is None:
                    genis = pd.DataFrame({b: g[var_p].reset_index(drop=True) for b, g in P["uzun"].groupby("birim", sort=False)})
                baslik = var_p
            else:
                genis = df_raw[genis_sec] if len(genis_sec) >= 2 else None
                baslik = "seçilen sütunlar"
            if genis is None:
                st.info("En az 2 birim gerekir: panel verisi yükleyin ya da geniş formatta en az 2 sütun seçin.")
            else:
                try:
                    with st.spinner("Panel birim kök testleri hesaplanıyor (Monte Carlo, birkaç saniye sürebilir)..."):
                        birim_tab, ozet, N = _panel_kok(genis, max_lag, "c" if det_p == "Sabit" else "ct")
                    st.subheader(f"Panel Birim Kök Testleri — {baslik}")
                    st.caption(f"H0: Tüm birimlerde birim kök vardır  |  {N} birim  |  Deterministik: {det_p}  |  α = {alpha}")
                    ozet["Karar"] = ozet["p-değeri"].apply(lambda p: "🟢 H0 reddedildi" if p <= alpha else "🔴 Reddedilemedi")
                    st.dataframe(ozet, width="stretch", hide_index=True)
                    st.markdown("**Birim bazında ADF sonuçları**")
                    st.dataframe(birim_tab, width="stretch", hide_index=True)
                    ret = ozet[ozet["p-değeri"] <= alpha]["Test"].tolist()
                    yorum_goster("Panel Birim Kök Testleri", [
                        (f"H₀ reddeden testler: {', '.join(ret)}." if ret else "Hiçbir test H₀'ı reddetmedi; panel serisi birim kök içermektedir."),
                        "IPS, Fisher-ADF ve Choi testlerinde ret, en az bir birimin durağan olduğunu; LLC'de ret, tüm birimlerin ortak bir durağanlık parametresiyle durağan olduğunu gösterir.",
                        f"Birimlerin {int((birim_tab['p-değeri'] <= alpha).sum())} / {len(birim_tab)} tanesi tek başına ADF testine göre durağandır.",
                    ], "Birimler arasında ortak şoklar (yatay kesit bağımlılığı) varsa bu testler aşırı ret verebilir.")
                    results_export["Panel_Birim_Kok"] = ozet
                    results_export["Panel_Birimler"] = birim_tab
                except Exception as e:
                    st.error(f"Panel birim kök testi hesaplanamadı: {e}")
        else:
            if P is None:
                st.info("Panel eşbütünleşme için uzun formatta panel verisi gerekir (birim, dönem, Y ve X sütunları).")
            else:
                try:
                    with st.spinner("Panel eşbütünleşme testleri hesaplanıyor (Monte Carlo, birkaç saniye sürebilir)..."):
                        birim_tab, ozet, N = _panel_esb(P["uzun"], y_p, x_p, max_lag)
                    st.subheader(f"Panel Eşbütünleşme — {y_p} ~ {x_p}")
                    st.caption(f"H0: Eşbütünleşme yoktur  |  {N} birim  |  α = {alpha}")
                    ozet["Karar"] = ozet["p-değeri"].apply(lambda p: "🟢 Eşbütünleşme var" if p <= alpha else "🔴 Bulunamadı")
                    st.dataframe(ozet, width="stretch", hide_index=True)
                    st.markdown("**Birim bazında Engle-Granger artık ADF sonuçları**")
                    st.dataframe(birim_tab, width="stretch", hide_index=True)
                    yorum_goster("Panel Eşbütünleşme", [
                        f"**{r['Test']}:** istatistik = {r['İstatistik']:.4f}, p = {p_yaz(r['p-değeri'])}. " + ("Panel genelinde eşbütünleşme vardır." if r["p-değeri"] <= alpha else "Eşbütünleşme bulunamadı.")
                        for _, r in ozet.iterrows()
                    ], "Pedroni grup-ADF birimlere farklı eğim tanır; Kao ortak eğim varsayar.")
                    results_export["Panel_Esbutunlesme"] = ozet
                    results_export["Panel_Birimler"] = birim_tab
                except Exception as e:
                    st.error(f"Panel eşbütünleşme testi hesaplanamadı: {e}")

        if results_export:
            excel_bytes = df_to_excel(results_export)
            st.download_button("⬇️ Excel'e Aktar", data=excel_bytes, file_name="panel_veri.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.markdown(alt_bilgi_html(), unsafe_allow_html=True)
