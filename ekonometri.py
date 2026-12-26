"""Ekonometrik Test Paketi — hesaplama çekirdeği.
© Mustafa Sabri Doğruyol · https://msabridogruyol.com

Arayüzden bağımsız, test edilebilir fonksiyonlar. Kritik değerleri özel tablolara bağlı testlerde
(Fourier ADF/KPSS, panel testleri) p-değerleri, testin sıfır hipotezi altında Monte Carlo
simülasyonuyla, verinin kendi örneklem büyüklüğü ve gecikme yapısı için hesaplanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────────────────────
# Genel yardımcılar
# ─────────────────────────────────────────

def gecikme_ust(n: int, kullanici: int) -> int:
    """Gecikme üst sınırı: kullanıcının değeri, Schwert kuralı ve örneklem büyüklüğüyle sınırlanır."""
    schwert = int(np.floor(12 * (n / 100) ** 0.25))
    return int(max(1, min(kullanici, schwert, n // 4)))


def _ols(y: np.ndarray, X: np.ndarray):
    """En küçük kareler: katsayılar, standart hatalar, artıklar, SSR."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    ssr = float(e @ e)
    dof = max(1, len(y) - X.shape[1])
    s2 = ssr / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return beta, se, e, ssr, cov


def _deterministik(T: int, det: str, ek=None) -> np.ndarray:
    cols = [] if det == "n" else [np.ones(T)]
    if det in ("ct", "t"):
        cols.append(np.arange(1, T + 1, dtype=float))
    if ek is not None:
        cols.extend(ek)
    return np.column_stack(cols) if cols else np.empty((T, 0))


def adf_t(y: np.ndarray, p: int, det: str = "c", ek_fn=None) -> float:
    """ADF regresyonunda y_{t-1} katsayısının t istatistiği (sabit p gecikme).
    ek_fn(T) ek deterministik sütunlar (ör. Fourier terimleri) döndürebilir."""
    y = np.asarray(y, float)
    dy = np.diff(y)
    T = len(dy)
    rows = T - p
    Y = dy[p:]
    cols = [y[p:-1]]
    for i in range(1, p + 1):
        cols.append(dy[p - i:T - i])
    D = _deterministik(len(y), det, ek_fn(len(y)) if ek_fn else None)[p + 1:]
    X = np.column_stack(cols + [D])
    b, se, *_ = _ols(Y, X)
    return float(b[0] / se[0]) if se[0] > 0 else np.nan


def adf_gecikme_aic(y: np.ndarray, pmax: int, det: str = "c", ek_fn=None) -> int:
    """ADF gecikmesini ortak örneklemde AIC ile seçer."""
    y = np.asarray(y, float)
    dy = np.diff(y)
    T = len(dy)
    D_all = _deterministik(len(y), det, ek_fn(len(y)) if ek_fn else None)
    best, best_p = np.inf, 0
    for p in range(0, pmax + 1):
        Y = dy[pmax:]
        cols = [y[pmax:-1]] + [dy[pmax - i:T - i] for i in range(1, p + 1)]
        X = np.column_stack(cols + [D_all[pmax + 1:]])
        _, _, e, ssr, _ = _ols(Y, X)
        n = len(Y)
        aic = n * np.log(ssr / n) + 2 * X.shape[1]
        if aic < best:
            best, best_p = aic, p
    return best_p


def mc_p(stat: float, dagilim: np.ndarray, sol: bool = True) -> float:
    """Simüle edilmiş dağılıma göre p-değeri (sol kuyruk: küçük değerler H0'ı reddeder)."""
    d = np.asarray(dagilim)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(stat):
        return np.nan
    if sol:
        return float((np.sum(d <= stat) + 1) / (len(d) + 1))
    return float((np.sum(d >= stat) + 1) / (len(d) + 1))


def mc_kritik(dagilim: np.ndarray, sol: bool = True) -> dict:
    d = np.asarray(dagilim)
    d = d[np.isfinite(d)]
    q = (1, 5, 10) if sol else (99, 95, 90)
    v = np.percentile(d, q)
    return {"1%": float(v[0]), "5%": float(v[1]), "10%": float(v[2])}


# ─────────────────────────────────────────
# Fourier ADF (Enders & Lee, 2012) ve Fourier KPSS (Becker, Enders & Lee, 2006)
# ─────────────────────────────────────────

def _fourier(k: int):
    def f(T):
        t = np.arange(1, T + 1)
        return [np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)]
    return f


def fadf(y, k: int, det: str, pmax: int, tekrar: int = 1500, tohum: int = 1):
    """Fourier ADF. Döner: dict(stat, p, kritik, gecikme, F, F_p)."""
    y = np.asarray(pd.Series(y).dropna(), float)
    n = len(y)
    fk = _fourier(k)
    pmax = gecikme_ust(n, pmax)
    p = adf_gecikme_aic(y, pmax, det, fk)
    stat = adf_t(y, p, det, fk)
    F = _fourier_F(y, p, det, k)
    rng = np.random.default_rng(tohum)
    sim_t, sim_F = np.empty(tekrar), np.empty(tekrar)
    for r in range(tekrar):
        ys = np.cumsum(rng.standard_normal(n))
        ps = adf_gecikme_aic(ys, pmax, det, fk)  # gecikme seçimi simülasyonda da tekrarlanır
        sim_t[r] = adf_t(ys, ps, det, fk)
        sim_F[r] = _fourier_F(ys, ps, det, k)
    return {"stat": stat, "p": mc_p(stat, sim_t), "kritik": mc_kritik(sim_t), "gecikme": p,
            "F": F, "F_p": mc_p(F, sim_F, sol=False), "F_kritik5": float(np.percentile(sim_F, 95)), "n": n}


def _fourier_F(y, p, det, k):
    """Fourier terimlerinin (sin, cos) ortak anlamlılığı için F istatistiği (FADF regresyonunda)."""
    y = np.asarray(y, float)
    dy = np.diff(y)
    T = len(dy)
    Y = dy[p:]
    lag_cols = [y[p:-1]] + [dy[p - i:T - i] for i in range(1, p + 1)]
    D_r = _deterministik(len(y), det)[p + 1:]
    D_u = _deterministik(len(y), det, _fourier(k)(len(y)))[p + 1:]
    _, _, _, ssr_u, _ = _ols(Y, np.column_stack(lag_cols + [D_u]))
    _, _, _, ssr_r, _ = _ols(Y, np.column_stack(lag_cols + [D_r]))
    dof = len(Y) - (len(lag_cols) + D_u.shape[1])
    return float(((ssr_r - ssr_u) / 2) / (ssr_u / max(1, dof)))


def _kpss_stat(y, X, l):
    _, _, e, _, _ = _ols(y, X)
    T = len(e)
    S = np.cumsum(e)
    s2 = e @ e / T
    for j in range(1, l + 1):
        w = 1 - j / (l + 1)
        s2 += 2 * w * (e[j:] @ e[:-j]) / T
    return float((S @ S) / (T ** 2 * s2))


def fkpss(y, k: int, det: str, tekrar: int = 1500, tohum: int = 2):
    """Fourier KPSS. H0: (Fourier ile modellenen yumuşak kırılmalar etrafında) durağanlık."""
    y = np.asarray(pd.Series(y).dropna(), float)
    n = len(y)
    l = int(np.floor(12 * (n / 100) ** 0.25))
    X = _deterministik(n, det, _fourier(k)(n))
    stat = _kpss_stat(y, X, l)
    rng = np.random.default_rng(tohum)
    sim = np.array([_kpss_stat(rng.standard_normal(n), X, l) for _ in range(tekrar)])
    return {"stat": stat, "p": mc_p(stat, sim, sol=False), "kritik": mc_kritik(sim, sol=False), "bant": l, "n": n}


# ─────────────────────────────────────────
# Nedensellik
# ─────────────────────────────────────────

def var_gecikme(data: pd.DataFrame, pmax: int, kriter: str = "aic") -> int:
    from statsmodels.tsa.vector_ar.var_model import VAR
    try:
        sec = VAR(data).select_order(maxlags=max(1, pmax))
        return int(max(1, getattr(sec, kriter)))
    except Exception:
        return 1


def duragan_mi(s: pd.Series, alpha: float) -> bool:
    from statsmodels.tsa.stattools import adfuller
    try:
        return adfuller(s.dropna(), autolag="AIC", regression="c")[1] <= alpha
    except Exception:
        return False


def entegrasyon_derecesi(s: pd.Series, alpha: float) -> int:
    from statsmodels.tsa.stattools import adfuller
    x = s.dropna()
    for d in range(3):
        try:
            if adfuller(x, autolag="AIC", regression="c")[1] <= alpha:
                return d
        except Exception:
            pass
        x = x.diff().dropna()
    return 2


def hazirla_cift(y: pd.Series, x: pd.Series, alpha: float, fark_al: bool):
    """Granger/BC için çift seriyi hazırlar; gerekirse durağan olmayan serilerin farkını alır."""
    d = pd.concat([y, x], axis=1).dropna()
    d.columns = ["y", "x"]
    notlar = []
    if fark_al:
        for c in ["y", "x"]:
            if not duragan_mi(d[c], alpha):
                d[c] = d[c].diff()
                notlar.append(c)
        d = d.dropna()
    return d, notlar


def granger(y: pd.Series, x: pd.Series, pmax: int, kriter: str = "aic"):
    """Gecikmesi bilgi kriteriyle seçilen Granger testi (x → y). Döner: (F, p, gecikme, sd1, sd2)."""
    from statsmodels.tsa.stattools import grangercausalitytests
    d = pd.concat([y, x], axis=1).dropna()
    p = var_gecikme(d, gecikme_ust(len(d), pmax), kriter)
    r = grangercausalitytests(d.values, maxlag=[p])[p][0]["ssr_ftest"]
    return float(r[0]), float(r[1]), p, int(r[3]), int(r[2])


def breitung_candelon(y: pd.Series, x: pd.Series, p: int, omegalar):
    """Breitung & Candelon (2006) frekans alanında nedensellik (x → y).
    y_t = c + Σα_k y_{t-k} + Σβ_k x_{t-k} + e,  H0(ω): Σβ_k cos(kω) = 0 ve Σβ_k sin(kω) = 0.
    p ≥ 3 olmalıdır. Döner: [(ω, F, p, sd1, sd2)]."""
    p = max(3, int(p))
    d = pd.concat([y, x], axis=1).dropna().values
    T = len(d)
    Y = d[p:, 0]
    cols = [np.ones(T - p)]
    for k in range(1, p + 1):
        cols.append(d[p - k:T - k, 0])
    for k in range(1, p + 1):
        cols.append(d[p - k:T - k, 1])
    X = np.column_stack(cols)
    b, _, e, ssr, cov = _ols(Y, X)
    dof = len(Y) - X.shape[1]
    bx = slice(1 + p, 1 + 2 * p)
    sonuc = []
    for w in omegalar:
        kk = np.arange(1, p + 1)
        R = [np.cos(kk * w)]
        if abs(np.sin(w)) > 1e-8:
            R.append(np.sin(kk * w))
        Rm = np.zeros((len(R), X.shape[1]))
        for i, r in enumerate(R):
            Rm[i, bx] = r
        rb = Rm @ b
        V = Rm @ cov @ Rm.T
        q = len(R)
        F = float(rb @ np.linalg.solve(V, rb) / q)
        sonuc.append((float(w), F, float(1 - stats.f.cdf(F, q, dof)), q, dof))
    return sonuc


def ecm_nedensellik(y: pd.Series, x: pd.Series, pmax: int):
    """Engle-Granger iki aşamalı ECM ile nedensellik (x → y).
    Uzun dönem: hata düzeltme teriminin katsayısı negatif ve anlamlı olmalı (t testi).
    Kısa dönem: gecikmeli Δx katsayılarının ortak anlamlılığı (F testi)."""
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    from statsmodels.tsa.stattools import coint
    d = pd.concat([y, x], axis=1).dropna()
    d.columns = ["y", "x"]
    _, p_coint, _ = coint(d["y"], d["x"])
    uzun = OLS(d["y"], add_constant(d["x"])).fit()
    ect = uzun.resid
    dy, dx = d["y"].diff(), d["x"].diff()
    P = gecikme_ust(len(d), pmax)
    en_iyi = None
    for p in range(1, min(P, 8) + 1):
        X = pd.concat([ect.shift(1).rename("ECT")] + [dy.shift(i).rename(f"dy_L{i}") for i in range(1, p + 1)]
                      + [dx.shift(i).rename(f"dx_L{i}") for i in range(1, p + 1)], axis=1)
        Z = pd.concat([dy.rename("dy"), X], axis=1).dropna().iloc[P:]
        r = OLS(Z["dy"], add_constant(Z.drop(columns="dy"))).fit()
        if en_iyi is None or r.aic < en_iyi[0].aic:
            en_iyi = (r, p)
    r, p = en_iyi
    kisa = r.f_test(", ".join(f"dx_L{i} = 0" for i in range(1, p + 1)))
    lam, t_l, p_l = float(r.params["ECT"]), float(r.tvalues["ECT"]), float(r.pvalues["ECT"])
    return {"lambda": lam, "t": t_l, "p_uzun": p_l,
            "F_kisa": float(np.squeeze(kisa.fvalue)), "p_kisa": float(kisa.pvalue),
            "gecikme": p, "p_coint": float(p_coint), "n": int(r.nobs), "beta": float(uzun.params.iloc[1])}


# ─────────────────────────────────────────
# Eşbütünleşme
# ─────────────────────────────────────────

def johansen(data: pd.DataFrame, pmax: int, det_order: int, alpha: float):
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    p = var_gecikme(data, gecikme_ust(len(data), pmax))
    k = max(0, p - 1)
    r = coint_johansen(data.values, det_order=det_order, k_ar_diff=k)
    sut = {0.10: 0, 0.05: 1, 0.01: 2}.get(alpha, 1)
    satir, rank_iz, rank_mx = [], None, None
    for i in range(len(r.lr1)):
        iz_ret = r.lr1[i] > r.cvt[i, sut]
        mx_ret = r.lr2[i] > r.cvm[i, sut]
        if rank_iz is None and not iz_ret:
            rank_iz = i
        if rank_mx is None and not mx_ret:
            rank_mx = i
        satir.append({"H₀: rank ≤": i, "İz istatistiği": round(float(r.lr1[i]), 4),
                      f"İz kritik (%{int((1 - alpha) * 100)})": round(float(r.cvt[i, sut]), 3),
                      "İz kararı": "Ret" if iz_ret else "Reddedilemedi",
                      "Maks. özdeğer": round(float(r.lr2[i]), 4),
                      f"Maks. kritik (%{int((1 - alpha) * 100)})": round(float(r.cvm[i, sut]), 3),
                      "Maks. kararı": "Ret" if mx_ret else "Reddedilemedi"})
    m = data.shape[1]
    return pd.DataFrame(satir), (m if rank_iz is None else rank_iz), (m if rank_mx is None else rank_mx), k


def phillips_ouliaris(y: pd.Series, x: pd.Series, tur: str = "Zt"):
    from arch.unitroot.cointegration import phillips_ouliaris as po
    d = pd.concat([y, x], axis=1).dropna()
    r = po(d.iloc[:, 0], d.iloc[:, [1]], trend="c", test_type=tur)
    cv = {int(k): float(v) for k, v in dict(r.critical_values).items()}
    return float(r.stat), float(r.pvalue), cv


def ardl_sinir(y: pd.Series, x: pd.Series, pmax: int):
    """ARDL sınır testi (Pesaran, Shin & Smith, 2001), durum III (kısıtsız sabit, trend yok).
    Gecikmeler AIC ile seçilir (her iki seri için en az 1). Kritik değer ve p-değerleri
    statsmodels'in sonlu örneklem simülasyonlarındandır."""
    from statsmodels.tsa.ardl import ARDL, UECM
    d = pd.concat([y, x], axis=1).dropna()
    d.columns = ["y", "x"]
    P = max(1, min(gecikme_ust(len(d), pmax), 6))
    en_iyi = None
    for p in range(1, P + 1):
        for q in range(1, P + 1):
            try:
                r = ARDL(d["y"].iloc[P:], p, d[["x"]].iloc[P:], q, trend="c").fit()
                if en_iyi is None or r.aic < en_iyi[0]:
                    en_iyi = (r.aic, p, q)
            except Exception:
                pass
    _, p, q = en_iyi
    b = UECM(d["y"], p, d[["x"]], q, trend="c").fit().bounds_test(case=3)
    cv = b.critical_values
    return {"F": float(b.statistic), "p_alt": float(b.pvalue["lower"]), "p_ust": float(b.pvalue["upper"]),
            "gecikme": (p, q), "kritik": {int(i): (float(cv.loc[i, "lower"]), float(cv.loc[i, "upper"])) for i in cv.index if i in (90.0, 95.0, 99.0)}}


GH_KRITIK = {  # Gregory & Hansen (1996), tek açıklayıcı değişken, ADF* / Zt*
    "C": {0.01: -5.13, 0.05: -4.61, 0.10: -4.34},
    "C/T": {0.01: -5.45, 0.05: -4.99, 0.10: -4.72},
    "C/S": {0.01: -5.47, 0.05: -4.95, 0.10: -4.68},
}


# ─────────────────────────────────────────
# Panel testleri (uzun format: birim × dönem). Birimler arası bağımsızlık varsayılır.
# ─────────────────────────────────────────

def _birim_adf(s: np.ndarray, pmax: int, det: str):
    p = adf_gecikme_aic(s, gecikme_ust(len(s), pmax), det)
    return adf_t(s, p, det), p


def panel_birim_kok(genis: pd.DataFrame, pmax: int, det: str = "c", tekrar: int = 400, tohum: int = 3):
    """genis: satırlar dönem, sütunlar birim (tek değişken).
    Döner: birim tablosu ve IPS, Fisher-ADF (Maddala-Wu), Choi Z, LLC istatistikleri."""
    from statsmodels.tsa.stattools import adfuller
    birimler, satir, t_list, p_list, lags, Ts = [], [], [], [], [], []
    for c in genis.columns:
        s = genis[c].dropna().values.astype(float)
        if len(s) < 10:
            continue
        t, p_lag = _birim_adf(s, pmax, det)
        try:
            p_mk = float(adfuller(s, maxlag=p_lag, autolag=None, regression=det)[1])
        except Exception:
            p_mk = np.nan
        birimler.append(c); t_list.append(t); p_list.append(p_mk); lags.append(p_lag); Ts.append(len(s))
        satir.append({"Birim": c, "n": len(s), "Gecikme": p_lag, "ADF t": round(t, 4), "p-değeri": round(p_mk, 4)})
    N = len(birimler)
    if N < 2:
        raise ValueError("Panel testi için en az 2 birimde en az 10 gözlem gerekir.")
    t_bar = float(np.mean(t_list))
    llc = _llc_t([genis[c].dropna().values.astype(float) for c in birimler], lags, det)
    rng = np.random.default_rng(tohum)
    sim_tbar, sim_llc = np.empty(tekrar), np.empty(tekrar)
    for r in range(tekrar):
        seriler = [np.cumsum(rng.standard_normal(T)) for T in Ts]
        ps = [adf_gecikme_aic(s, gecikme_ust(len(s), pmax), det) for s in seriler]
        sim_tbar[r] = np.mean([adf_t(s, p, det) for s, p in zip(seriler, ps)])
        sim_llc[r] = _llc_t(seriler, ps, det)
    pv = np.clip(np.array(p_list, float), 1e-12, 1 - 1e-12)
    fisher = float(-2 * np.sum(np.log(pv)))
    choi = float(np.sum(stats.norm.ppf(pv)) / np.sqrt(N))
    ozet = [
        {"Test": "Im-Pesaran-Shin (t-bar)", "İstatistik": round(t_bar, 4), "p-değeri": round(mc_p(t_bar, sim_tbar), 4),
         "Yöntem": f"Monte Carlo ({tekrar} tekrar)", "H₁": "En az bir birim durağan"},
        {"Test": "Levin-Lin-Chu (havuzlanmış t)", "İstatistik": round(llc, 4), "p-değeri": round(mc_p(llc, sim_llc), 4),
         "Yöntem": f"Monte Carlo ({tekrar} tekrar)", "H₁": "Tüm birimler durağan (ortak ρ)"},
        {"Test": "Fisher-ADF (Maddala-Wu)", "İstatistik": round(fisher, 4), "p-değeri": round(float(1 - stats.chi2.cdf(fisher, 2 * N)), 4),
         "Yöntem": f"χ²({2 * N})", "H₁": "En az bir birim durağan"},
        {"Test": "Choi Z (ters normal)", "İstatistik": round(choi, 4), "p-değeri": round(float(stats.norm.cdf(choi)), 4),
         "Yöntem": "N(0,1)", "H₁": "En az bir birim durağan"},
    ]
    return pd.DataFrame(satir), pd.DataFrame(ozet), N


def _llc_t(seriler, lags, det):
    """Levin-Lin-Chu (2002) havuzlanmış t istatistiği: birim bazında gecikme ve deterministik
    etkiler arındırılır, birim artık standart sapmasıyla normalize edilir, havuzlanmış regresyonla δ tahmin edilir."""
    E, V = [], []
    for s, p in zip(seriler, lags):
        dy = np.diff(s)
        T = len(dy)
        Y = dy[p:]
        ylag = s[p:-1]
        Z = [dy[p - i:T - i] for i in range(1, p + 1)]
        D = _deterministik(len(s), det)[p + 1:]
        W = np.column_stack(Z + [D]) if Z else D
        _, _, e, _, _ = _ols(Y, W)
        _, _, v, _, _ = _ols(ylag, W)
        b, _, u, ssr, _ = _ols(e, v[:, None])
        sig = np.sqrt(ssr / max(1, len(e) - p - 1))
        if sig > 0:
            E.append(e / sig); V.append(v / sig)
    e, v = np.concatenate(E), np.concatenate(V)
    d = (v @ e) / (v @ v)
    r = e - d * v
    s2 = (r @ r) / max(1, len(e) - 1)
    return float(d / np.sqrt(s2 / (v @ v)))


def panel_esbutunlesme(uzun: pd.DataFrame, birim: str, y: str, x: str, pmax: int, tekrar: int = 300, tohum: int = 4):
    """Artık tabanlı panel eşbütünleşme testleri (H0: eşbütünleşme yok).
    Pedroni grup-ADF: her birimde ayrı Engle-Granger regresyonu, artık ADF t'lerinin ortalaması.
    Kao ADF: sabit etkili (birime özgü sabit, ortak eğim) regresyon artıklarında havuzlanmış DF t'si.
    p-değerleri, her birimde bağımsız rassal yürüyüşler (eşbütünleşme yok) altında Monte Carlo ile."""
    gruplar = []
    for b, g in uzun[[birim, y, x]].dropna().groupby(birim, sort=False):
        if len(g) >= 10:
            gruplar.append((b, g[y].values.astype(float), g[x].values.astype(float)))
    if len(gruplar) < 2:
        raise ValueError("Panel eşbütünleşme için en az 2 birimde en az 10 gözlem gerekir.")
    lags = []
    satir = []
    tlist = []
    for b, yy, xx in gruplar:
        _, _, e, _, _ = _ols(yy, np.column_stack([np.ones(len(yy)), xx]))
        p = adf_gecikme_aic(e, gecikme_ust(len(e), pmax), "n")
        t = adf_t(e, p, "n")
        lags.append(p); tlist.append(t)
        satir.append({"Birim": b, "n": len(yy), "Gecikme": p, "Artık ADF t": round(t, 4)})
    grup_t = float(np.mean(tlist))
    kao = _kao_t([g[1] for g in gruplar], [g[2] for g in gruplar])
    rng = np.random.default_rng(tohum)
    Ts = [len(g[1]) for g in gruplar]
    sim_g, sim_k = np.empty(tekrar), np.empty(tekrar)
    for r in range(tekrar):
        ys = [np.cumsum(rng.standard_normal(T)) for T in Ts]
        xs = [np.cumsum(rng.standard_normal(T)) for T in Ts]
        ts = []
        for yy, xx in zip(ys, xs):
            _, _, e, _, _ = _ols(yy, np.column_stack([np.ones(len(yy)), xx]))
            ps = adf_gecikme_aic(e, gecikme_ust(len(e), pmax), "n")  # gecikme seçimi simülasyonda da tekrarlanır
            ts.append(adf_t(e, ps, "n"))
        sim_g[r] = np.mean(ts)
        sim_k[r] = _kao_t(ys, xs)
    ozet = pd.DataFrame([
        {"Test": "Pedroni grup-ADF (heterojen eğim)", "İstatistik": round(grup_t, 4), "p-değeri": round(mc_p(grup_t, sim_g), 4)},
        {"Test": "Kao ADF (ortak eğim, sabit etkiler)", "İstatistik": round(kao, 4), "p-değeri": round(mc_p(kao, sim_k), 4)},
    ])
    return pd.DataFrame(satir), ozet, len(gruplar)


def _adf_n(e: np.ndarray, p: int) -> float:
    """Artıklarda sabitsiz ADF t istatistiği."""
    de = np.diff(e)
    T = len(de)
    Y = de[p:]
    X = np.column_stack([e[p:-1]] + [de[p - i:T - i] for i in range(1, p + 1)])
    b, se, *_ = _ols(Y, X)
    return float(b[0] / se[0]) if se[0] > 0 else np.nan


def _kao_t(ys, xs) -> float:
    yd = np.concatenate([y - y.mean() for y in ys])
    xd = np.concatenate([x - x.mean() for x in xs])
    beta = (xd @ yd) / (xd @ xd)
    E, L = [], []
    for y, x in zip(ys, xs):
        e = (y - y.mean()) - beta * (x - x.mean())
        E.append(e[1:]); L.append(e[:-1])
    e1, e0 = np.concatenate(E), np.concatenate(L)
    rho = (e0 @ e1) / (e0 @ e0)
    u = e1 - rho * e0
    s2 = (u @ u) / max(1, len(u) - 1)
    return float((rho - 1) / np.sqrt(s2 / (e0 @ e0)))
