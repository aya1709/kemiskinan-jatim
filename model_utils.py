"""Fungsi inti analisis (disalin dari notebook): OLS, stepwise AIC, VIF, Ridge, LOOCV, diagnostik."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, LeaveOneOut

Y = "Miskin"
X_ALL = ["TPT", "RLS", "UHH", "ln_PDRB", "Kota"]
NAMA_DAERAH = "Kabupaten_Kota"
EXCLUDE_PILIHAN = ["Kota Surabaya", "Nganjuk", "Lamongan", "Blitar", "Kota Malang"]
ALPHAS = np.logspace(-3, 3, 200)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_csv():
    """Cari file CSV pertama di folder data/ (nama file bebas)."""
    files = sorted(glob.glob(os.path.join(BASE_DIR, "data", "*.csv")))
    return files[0] if files else None


def load_data(src):
    df = pd.read_csv(src)
    df.columns = [c.strip() for c in df.columns]
    if "ln_PDRB" not in df.columns and "PDRB_perkapita" in df.columns:
        df["ln_PDRB"] = np.log(df["PDRB_perkapita"])
    wajib = [NAMA_DAERAH, Y, "PDRB_perkapita"] + X_ALL
    kurang = [c for c in wajib if c not in df.columns]
    if kurang:
        raise ValueError(f"Kolom berikut tidak ada di CSV: {kurang}")
    return df


def ols(X, y, names=None):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    p = A.shape[1]
    AtAi = np.linalg.inv(A.T @ A)
    beta = AtAi @ A.T @ y
    resid = y - A @ beta
    rss = resid @ resid
    tss = ((y - y.mean()) ** 2).sum()
    s2 = rss / (n - p)
    se = np.sqrt(np.diag(AtAi) * s2)
    t = beta / se
    pval = 2 * stats.t.sf(np.abs(t), n - p)
    hat = np.einsum("ij,jk,ik->i", A, AtAi, A)
    r2 = 1 - rss / tss
    adj = 1 - (1 - r2) * (n - 1) / (n - p)
    llf = -n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1)
    aic = -2 * llf + 2 * p
    fstat = ((tss - rss) / k) / s2 if k > 0 else np.nan
    fp = stats.f.sf(fstat, k, n - p) if k > 0 else np.nan
    names = ["const"] + (list(names) if names is not None else [f"x{i}" for i in range(k)])
    table = pd.DataFrame({"koef": beta, "se": se, "t": t, "p": pval}, index=names)
    return dict(table=table, beta=beta, resid=resid, rss=rss, r2=r2, adj_r2=adj, aic=aic,
                hat=hat, s2=s2, n=n, p=p, F=fstat, F_p=fp)


def vif_table(X, names):
    R = np.corrcoef(np.asarray(X, float), rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(R)), index=names, name="VIF")


def stepwise_aic(df, y, candidates):
    selected, best = [], ols(np.zeros((len(y), 0)), y)["aic"]
    log = [("awal (hanya intersep)", None, best)]
    while True:
        moves = []
        for c in candidates:
            if c not in selected:
                moves.append(("tambah", c, ols(df[selected + [c]], y)["aic"]))
        for c in selected:
            rest = [v for v in selected if v != c]
            moves.append(("buang", c, ols(df[rest], y)["aic"] if rest else ols(np.zeros((len(y), 0)), y)["aic"]))
        if not moves:
            break
        act, var, aic = min(moves, key=lambda m: m[2])
        if aic < best - 1e-9:
            selected = selected + [var] if act == "tambah" else [v for v in selected if v != var]
            best = aic
            log.append((act, var, aic))
        else:
            break
    return selected, pd.DataFrame(log, columns=["aksi", "variabel", "AIC"])


def _best_alpha(Z, y, folds):
    """Pilih λ dengan CV (MSE rata-rata antar fold), setara RidgeCV(scoring='neg_mean_squared_error', cv=folds)
    tetapi memakai SVD sehingga jauh lebih cepat."""
    mse = np.zeros((len(folds), len(ALPHAS)))
    for i, (tr, te) in enumerate(folds):
        mx, my = Z[tr].mean(0), y[tr].mean()
        U, s, Vt = np.linalg.svd(Z[tr] - mx, full_matrices=False)
        uy = U.T @ (y[tr] - my)
        coef = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + ALPHAS)) * uy[:, None])      # k x n_alpha
        pred = (Z[te] - mx) @ coef + my
        mse[i] = ((y[te][:, None] - pred) ** 2).mean(0)
    return ALPHAS[int(np.argmax(-mse.mean(0)))]


class RidgeModel:
    """Ridge terstandarisasi dengan λ dipilih lewat CV. Antarmuka: predict(DataFrame), alpha_, coef_, scale_."""
    def __init__(self, cv="loo"):
        self.cv = cv

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mean_, self.scale_ = X.mean(0), X.std(0)
        Z = (X - self.mean_) / self.scale_
        splitter = LeaveOneOut() if self.cv == "loo" else KFold(self.cv)
        self.alpha_ = _best_alpha(Z, y, list(splitter.split(Z)))
        r = Ridge(alpha=self.alpha_).fit(Z, y)
        self.coef_, self.intercept_ = r.coef_, r.intercept_
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.mean_) / self.scale_
        return Z @ self.coef_ + self.intercept_


def fit_ridge(d, yy):
    return RidgeModel("loo").fit(d[X_ALL], yy)


def _loocv(d, yy, cols=None, ridge=False):
    nn = len(d)
    pred = np.zeros(nn)
    for tr, te in LeaveOneOut().split(d):
        if ridge:
            pred[te] = RidgeModel(5).fit(d.iloc[tr][X_ALL], yy[tr]).predict(d.iloc[te][X_ALL])
        else:
            A = np.column_stack([np.ones(len(tr)), d.iloc[tr][cols].values])
            b = np.linalg.lstsq(A, yy[tr], rcond=None)[0]
            pred[te] = np.r_[1, d.iloc[te][cols].values[0]] @ b
    err = yy - pred
    return (np.sqrt((err ** 2).mean()), np.abs(err).mean(),
            1 - (err ** 2).sum() / ((yy - yy.mean()) ** 2).sum())


def cook_distance(m):
    return (m["resid"] ** 2 / (m["p"] * m["s2"])) * m["hat"] / (1 - m["hat"]) ** 2


def asumsi(m, Xdf):
    n = m["n"]
    e = m["resid"]
    sw = stats.shapiro(e)
    aux = ols(Xdf, e ** 2)
    bp = n * aux["r2"]
    bp_p = stats.chi2.sf(bp, Xdf.shape[1])
    return dict(shapiro_W=sw.statistic, shapiro_p=sw.pvalue, bp_LM=bp, bp_p=bp_p)


def get_scenarios(df):
    m_full = ols(df[X_ALL], df[Y].values, X_ALL)
    ck = cook_distance(m_full)
    exclude_cook = df.loc[ck > 4 / len(df), NAMA_DAERAH].tolist()
    return {
        "1. Data penuh": df.reset_index(drop=True),
        "2. Pilihan peneliti": df[~df[NAMA_DAERAH].isin(EXCLUDE_PILIHAN)].reset_index(drop=True),
        "3. Cook's D": df[~df[NAMA_DAERAH].isin(exclude_cook)].reset_index(drop=True),
    }, exclude_cook


def fit_scenario(d):
    """Fit OLS, Stepwise, Ridge + metrik LOOCV + diagnostik untuk satu skenario data."""
    yy = d[Y].values
    m_ols = ols(d[X_ALL], yy, X_ALL)
    sel, log = stepwise_aic(d, yy, X_ALL)
    m_step = ols(d[sel], yy, sel)
    ridge = fit_ridge(d, yy)
    r2_ridge = 1 - ((yy - ridge.predict(d[X_ALL])) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    ev = {"OLS": _loocv(d, yy, X_ALL), "Stepwise": _loocv(d, yy, sel), "Ridge": _loocv(d, yy, ridge=True)}
    kinerja = pd.DataFrame(
        {k: dict(RMSE_LOOCV=v[0], MAE_LOOCV=v[1], R2_LOOCV=v[2]) for k, v in ev.items()}).T
    kinerja["R2_insample"] = [m_ols["r2"], m_step["r2"], r2_ridge]
    kinerja["AIC"] = [m_ols["aic"], m_step["aic"], np.nan]
    ridge_coef = pd.DataFrame({"koef_terstandarisasi": ridge.coef_, "koef_skala_asli": ridge.coef_ / ridge.scale_}, index=X_ALL)
    return dict(d=d, y=yy, ols=m_ols, step=m_step, sel=sel, step_log=log, ridge=ridge,
                lam=ridge.alpha_, ridge_coef=ridge_coef, kinerja=kinerja,
                asumsi_ols=asumsi(m_ols, d[X_ALL]), asumsi_step=asumsi(m_step, d[sel]),
                vif=vif_table(d[X_ALL], X_ALL), cook=cook_distance(m_ols))


def predict(fit, x_row, model):
    """x_row: dict berisi TPT, RLS, UHH, ln_PDRB, Kota."""
    if model == "Ridge":
        return float(fit["ridge"].predict(pd.DataFrame([x_row])[X_ALL])[0])
    m = fit["ols"] if model == "OLS" else fit["step"]
    cols = X_ALL if model == "OLS" else fit["sel"]
    return float(m["beta"][0] + sum(b * x_row[c] for b, c in zip(m["beta"][1:], cols)))
