"""Dashboard Kemiskinan Jawa Timur (Flask).  Jalankan: python app.py  lalu buka http://127.0.0.1:5000"""
import base64
import io
from functools import lru_cache

import numpy as np
import pandas as pd
import seaborn as sns
from flask import Flask, Response, render_template, request
from matplotlib.figure import Figure
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import model_utils as mu
from model_utils import NAMA_DAERAH, X_ALL, Y

sns.set_theme(style="whitegrid")
app = Flask(__name__)

_path = mu.find_csv()
if _path is None:
    raise SystemExit("Letakkan file CSV dataset di folder data/ lalu jalankan ulang.")
DF = mu.load_data(_path)
SCEN, EX_COOK = mu.get_scenarios(DF)
SCEN_BY_ID = {k[0]: k for k in SCEN}          # "1" -> "1. Data penuh"
MODELS = ["OLS", "Stepwise", "Ridge"]


@lru_cache(maxsize=None)
def get_fit(name):
    return mu.fit_scenario(SCEN[name])


def png(fig):
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    return base64.b64encode(buf.getvalue()).decode()


def tbl(d, index=True, nd=4):
    return d.round(nd).to_html(classes="tbl", border=0, index=index)


@app.context_processor
def inject():
    sid = request.args.get("s", "1")
    sid = sid if sid in SCEN_BY_ID else "1"
    return dict(s=sid, scen_name=SCEN_BY_ID[sid], scen_names=SCEN_BY_ID, n=len(SCEN[SCEN_BY_ID[sid]]))


def cur():
    sid = request.args.get("s", "1")
    return get_fit(SCEN_BY_ID.get(sid, SCEN_BY_ID["1"]))


@app.route("/")
def ringkasan():
    cols = [Y, "TPT", "RLS", "UHH", "PDRB_perkapita", "ln_PDRB"]
    tipe = request.args.get("tipe", "Semua")
    cari = request.args.get("cari", "")
    dv = DF if tipe == "Semua" else DF[DF["Kota"] == (1 if tipe == "Kota" else 0)]
    if cari:
        dv = dv[dv[NAMA_DAERAH].str.contains(cari, case=False)]

    rows = []
    for c in cols:
        q1, q3 = DF[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = DF.loc[(DF[c] < lo) | (DF[c] > hi), NAMA_DAERAH].tolist()
        rows.append({"variabel": c, "batas_bawah": round(lo, 2), "batas_atas": round(hi, 2),
                     "n_outlier": len(out), "daerah": ", ".join(out)})

    v = request.args.get("v", Y)
    v = v if v in cols else Y
    f1 = Figure(figsize=(10, 3.5)); a = f1.subplots(1, 2)
    sns.histplot(DF[v], kde=True, ax=a[0]); sns.boxplot(y=DF[v], ax=a[1])
    f2 = Figure(figsize=(20, 3.8)); ax = f2.subplots(1, 5)
    for a_, c in zip(ax, X_ALL):
        sns.scatterplot(data=DF, x=c, y=Y, hue="Kota", palette={0: "tab:blue", 1: "tab:orange"}, ax=a_, legend=(c == "Kota"))
        a_.set_title(f"{Y} vs {c}")
    f3 = Figure(figsize=(6, 4.5)); a3 = f3.subplots()
    sns.heatmap(DF[[Y] + X_ALL].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=a3)

    top, low = DF.loc[DF[Y].idxmax()], DF.loc[DF[Y].idxmin()]
    return render_template("ringkasan.html", page="ringkasan", tipe=tipe, cari=cari, v=v, cols=cols,
                           data=tbl(dv, index=False, nd=3), desc=tbl(DF[cols + ["Kota"]].describe(), nd=3),
                           outlier=tbl(pd.DataFrame(rows), index=False), top=top, low=low, mean=DF[Y].mean(),
                           f1=png(f1), f2=png(f2), f3=png(f3),
                           t5=tbl(DF.nlargest(5, Y)[[NAMA_DAERAH, Y]], index=False),
                           b5=tbl(DF.nsmallest(5, Y)[[NAMA_DAERAH, Y]], index=False), total=len(DF))


@app.route("/model")
def model():
    fit = cur()
    m = request.args.get("m", "OLS")
    m = m if m in MODELS else "OLS"
    info, table, extra, plot = "", "", "", None
    if m == "OLS":
        o = fit["ols"]
        info = f"R² = {o['r2']:.4f} | Adj R² = {o['adj_r2']:.4f} | AIC = {o['aic']:.2f} | F = {o['F']:.2f} (p = {o['F_p']:.2e})"
        table = tbl(o["table"])
    elif m == "Stepwise":
        o = fit["step"]
        info = (f"Variabel terpilih: {', '.join(fit['sel']) or '(hanya intersep)'} | R² = {o['r2']:.4f} | "
                f"Adj R² = {o['adj_r2']:.4f} | AIC = {o['aic']:.2f}")
        table = tbl(o["table"]); extra = tbl(fit["step_log"], index=False, nd=3)
    else:
        info = f"λ terpilih (CV) = {fit['lam']:.4f}"
        table = tbl(fit["ridge_coef"])
        Z = StandardScaler().fit_transform(fit["d"][X_ALL])
        paths = np.array([Ridge(alpha=a).fit(Z, fit["y"]).coef_ for a in mu.ALPHAS])
        f = Figure(figsize=(7, 4.2)); ax = f.subplots()
        for j, c in enumerate(X_ALL):
            ax.plot(mu.ALPHAS, paths[:, j], label=c)
        ax.set_xscale("log"); ax.axvline(fit["lam"], color="k", ls="--", label=f"λ CV = {fit['lam']:.2f}")
        ax.set_xlabel("λ (log)"); ax.set_ylabel("Koefisien (terstandarisasi)"); ax.set_title("Jejak koefisien Ridge"); ax.legend()
        plot = png(f)
    k = fit["kinerja"]
    fb = Figure(figsize=(6, 3.8)); axb = fb.subplots()
    k[["RMSE_LOOCV", "MAE_LOOCV"]].plot(kind="bar", rot=0, ax=axb); axb.set_title("Perbandingan LOOCV (lebih kecil lebih baik)")
    tab = pd.concat({s: f_["kinerja"][["RMSE_LOOCV", "MAE_LOOCV", "R2_LOOCV"]] for s, f_ in
                     ((nm, get_fit(nm)) for nm in SCEN)}, names=["skenario", "model"])
    return render_template("model.html", page="model", m=m, models=MODELS, info=info, table=table, extra=extra,
                           plot=plot, kinerja=tbl(k), terbaik=k["RMSE_LOOCV"].idxmin(), fbar=png(fb),
                           antar=tbl(tab), pilihan=", ".join(mu.EXCLUDE_PILIHAN), cook=", ".join(EX_COOK))


@app.route("/diagnostik")
def diagnostik():
    fit = cur()
    d, nn = fit["d"], len(fit["d"]); thr = 4 / nn
    infl = pd.DataFrame({"daerah": d[NAMA_DAERAH], "cook_D": fit["cook"]}).query("cook_D > @thr").sort_values("cook_D", ascending=False)
    m = fit["ols"]; fitted = fit["y"] - m["resid"]
    f = Figure(figsize=(16, 4)); ax = f.subplots(1, 3)
    ax[0].stem(range(nn), fit["cook"]); ax[0].axhline(thr, color="r", ls="--"); ax[0].set_title("Cook's distance")
    ax[1].scatter(fitted, m["resid"]); ax[1].axhline(0, color="k"); ax[1].set_title("Residual vs fitted")
    stats.probplot(m["resid"], plot=ax[2]); ax[2].set_title("Q-Q plot residual")
    stud = m["resid"] / (np.sqrt(m["s2"]) * np.sqrt(1 - m["hat"]))
    dg = pd.DataFrame({"daerah": d[NAMA_DAERAH], "resid_terstudentisasi": stud, "cook_D": fit["cook"]})
    dg["|resid|>2"] = dg["resid_terstudentisasi"].abs() > 2
    dg = dg[dg["|resid|>2"] | (dg["cook_D"] > thr)].sort_values("cook_D", ascending=False)
    return render_template("diagnostik.html", page="diagnostik", thr=thr,
                           asumsi=[("OLS penuh", fit["asumsi_ols"]), ("Stepwise", fit["asumsi_step"])],
                           vif=tbl(fit["vif"].to_frame(), nd=2), infl=tbl(infl, index=False), diag=tbl(dg, index=False, nd=3),
                           fig=png(f))


def _f(name, default, lo=None, hi=None):
    try:
        x = float(request.args.get(name, default))
    except ValueError:
        x = default
    return x


@app.route("/simulator")
def simulator():
    fit = cur()
    tpt, rls, uhh = _f("tpt", DF.TPT.mean()), _f("rls", DF.RLS.mean()), _f("uhh", DF.UHH.mean())
    pdrb = max(_f("pdrb", DF.PDRB_perkapita.median()), 1.0)
    tipe = request.args.get("tipe", "Kabupaten")
    x = {"TPT": tpt, "RLS": rls, "UHH": uhh, "ln_PDRB": float(np.log(pdrb)), "Kota": 1 if tipe == "Kota" else 0}
    hasil = {m: mu.predict(fit, x, m) for m in MODELS}
    dr = request.args.get("dr", DF[NAMA_DAERAH].iloc[0])
    r = DF[DF[NAMA_DAERAH] == dr]
    r = r.iloc[0] if len(r) else DF.iloc[0]
    var = request.args.get("var", "TPT"); var = var if var in ("TPT", "RLS", "UHH") else "TPT"
    delta = _f("delta", 0.5)
    xr = {c: float(r[c]) for c in X_ALL}; x2 = dict(xr); x2[var] += delta
    base = {m: mu.predict(fit, xr, m) for m in MODELS}
    baru = {m: mu.predict(fit, x2, m) for m in MODELS}
    rng = {c: (float(DF[c].min()), float(DF[c].max())) for c in ["TPT", "RLS", "UHH", "PDRB_perkapita"]}
    return render_template("simulator.html", page="simulator", v=dict(tpt=tpt, rls=rls, uhh=uhh, pdrb=pdrb, tipe=tipe),
                           hasil=hasil, rng=rng, mean=DF[Y].mean(), terbaik=fit["kinerja"]["RMSE_LOOCV"].idxmin(),
                           daerah=DF[NAMA_DAERAH].tolist(), dr=r[NAMA_DAERAH], aktual=r[Y], base=base, baru=baru,
                           var=var, delta=delta)


@app.route("/tentang")
def tentang():
    return render_template("tentang.html", page="tentang")


@app.route("/unduh/<nama>")
def unduh(nama):
    if nama == "data":
        out = DF.to_csv(index=False)
    else:
        out = pd.concat({s: get_fit(s)["kinerja"] for s in SCEN}, names=["skenario", "model"]).to_csv()
    return Response(out, mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename={nama}.csv"})

if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)