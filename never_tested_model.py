"""
RUPHIA 2021: predicting who has NEVER tested for HIV (participants aged 15+, refugee settlements, Uganda)

Usage:  python never_tested_model.py
        (finds ruphia2021adultind.dta in ./data, in this folder, or up to 3 folders above it,
         and writes results to an "outputs" folder next to this script)
   or:  python never_tested_model.py "<folder with ruphia2021adultind.dta>" "<output folder>"
Needs:  pandas, pyreadstat, numpy, scikit-learn, statsmodels, matplotlib, shap
The original .dta files are only read, never written.

Design choices
- Outcome: evertested == 2 (never tested) -> 1; evertested == 1 -> 0; missing (99) dropped.
- Predictors: only things a health worker could ask at first contact. Every HIV testing,
  diagnosis, care, ART, PMTCT/ANC-testing variable and the biomarker HIV status are excluded
  (leakage / not available before a test).
- Weights: intwt0 (interview weight). Variance unit varunit (40 EAs), single stratum.
- Validation: 5-fold cross-validation grouped by varunit (whole clusters held out),
  repeated 20 times with different cluster splits. All metrics are survey-weighted.
- Models: (1) weighted logistic regression (baseline, pre-specified main effects)
          (2) weighted gradient boosting (HistGradientBoosting, fixed modest settings)
- Inference: survey-weighted logistic regression on the full data with cluster-robust
  (varunit) SEs = Taylor linearisation for a single-stratum design.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, pyreadstat
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
def find_data():
    if os.path.exists(os.path.join(HERE, "data", "ruphia2021adultind.dta")):
        return os.path.join(HERE, "data")
    d = HERE
    for _ in range(4):
        if os.path.exists(os.path.join(d, "ruphia2021adultind.dta")):
            return d
        d = os.path.dirname(d)
    sys.exit("Could not find ruphia2021adultind.dta. Put it in the data/ folder next to this script, "
             "or give the data folder as the first argument. The data are not in this repository: "
             "request them from the PHIA Project (https://phia-data.icap.columbia.edu).")
DATA = sys.argv[1] if len(sys.argv) > 1 else find_data()
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "outputs")
print(f"Reading data from: {DATA}\nWriting results to: {OUT}")
os.makedirs(OUT, exist_ok=True)
SEED, NREP, K = 2021, 20, 5

df, meta = pyreadstat.read_dta(os.path.join(DATA, "ruphia2021adultind.dta"), encoding="cp1252")

# ---------------- outcome ----------------
df = df[df.evertested.isin([1, 2])].copy()
df["y"] = (df.evertested == 2).astype(int)

# ---------------- predictors ----------------
def cat(s, mapping, missing="Missing"):
    return s.map(mapping).fillna(missing)

X = pd.DataFrame(index=df.index)
X["age_group"] = pd.cut(df.age, [14, 19, 24, 34, 49, 200], labels=["15-19", "20-24", "25-34", "35-49", "50+"]).astype(str)
X["region"] = cat(df.region, {1: "West Nile", 2: "Southwestern"})
X["country_origin"] = cat(df.countryorigin_ru, {4: "South Sudan", 3: "DRC", 1: "Burundi/Rwanda/other", 2: "Burundi/Rwanda/other", 96: "Burundi/Rwanda/other"})
X["time_in_settlement"] = cat(df.livetime_recode, {1: "0-2 years", 2: "3-5 years", 3: "6+ years", 4: "6+ years"})
X["education"] = cat(df.education, {1: "None", 2: "Primary", 3: "Secondary+", 4: "Secondary+"})
X["wealth_quintile"] = cat(df.wealthquintile, {1: "Q1 lowest", 2: "Q2", 3: "Q3", 4: "Q4", 5: "Q5 highest"})
X["marital"] = cat(df.married, {1: "Never married", 2: "Married/cohabiting", 3: "Divorced/separated/widowed", 4: "Divorced/separated/widowed"})
X["religion"] = cat(df.religion_ru, {1: "Catholic", 2: "Anglican/Protestant", 5: "Pentecostal/other Christian", 3: "Pentecostal/other Christian", 6: "Pentecostal/other Christian", 7: "Muslim/other", 96: "Muslim/other"})
X["worked_12m"] = cat(df.work12mo, {1: "Yes", 2: "No"})
X["health_facility_visit_12m"] = cat(df.hflast12mo, {1: "Yes", 2: "No"})
# sexual history combined into one variable so levels are not collinear
X["sexual_activity"] = np.select([df.sexever == 2, df.sex12months == 1, df.sex12months == 2],
                                 ["Never had sex", "Sex in last 12m", "Sex, not in last 12m"], "Missing")
X["two_plus_lifetime_partners"] = np.where(df.sexpartnersever == 2, "Yes", np.where(df.sexpartnersever.isin([0, 1]), "No", "Missing"))
# sex and pregnancy history combined (pregnancy only asked of women)
X["sex_and_pregnancy"] = np.where(df.gender == 1, "Male",
                                  "Female, " + cat(df.everpregnant, {1: "ever pregnant", 2: "never pregnant"}, "pregnancy missing"))
X["alcohol_use"] = cat(df.alcfreq, {0: "Never", 1: "Any", 2: "Any", 3: "Any", 4: "Any"})
X["chronic_condition"] = cat(df.chroniccond_i, {1: "None reported", 2: "Has a condition"})
X["phq2_over3"] = cat(df.phq2scoreoverthree, {1: "Yes", 2: "No"})
X["gad2_over3"] = cat(df.gad2scoreoverthree, {1: "Yes", 2: "No"})

REF = {"sex_and_pregnancy": "Male", "age_group": "25-34", "region": "West Nile", "country_origin": "South Sudan",
       "time_in_settlement": "3-5 years", "education": "Primary", "wealth_quintile": "Q3",
       "marital": "Married/cohabiting", "religion": "Catholic", "worked_12m": "No",
       "health_facility_visit_12m": "Yes", "sexual_activity": "Sex in last 12m",
       "two_plus_lifetime_partners": "No", "alcohol_use": "Never",
       "chronic_condition": "None reported", "phq2_over3": "No", "gad2_over3": "No"}
# small "Missing" cells are folded into the reference to avoid unstable estimates
for c in X:
    if (X[c] == "Missing").sum() < 30:
        X.loc[X[c] == "Missing", c] = REF[c]

def design(X):
    parts = []
    for c in X:
        d = pd.get_dummies(X[c], prefix=c, prefix_sep=": ").astype(float)
        d = d.drop(columns=f"{c}: {REF[c]}")
        parts.append(d)
    return pd.concat(parts, axis=1)

Xd = design(X)
assert np.linalg.matrix_rank(np.c_[np.ones(len(Xd)), Xd.values]) == Xd.shape[1] + 1, "collinear design"
y = df.y.values
w = df.intwt0.values / df.intwt0.mean()
g = df.varunit.values

# ---------------- descriptive table ----------------
rows = []
for c in X:
    for lev in sorted(X[c].unique()):
        m = (X[c] == lev).values
        rows.append([c, lev, int(m.sum()), int(y[m].sum()), round(100 * np.average(y[m], weights=w[m]), 1)])
desc = pd.DataFrame(rows, columns=["variable", "level", "n", "n_never_tested", "weighted_%_never_tested"])
desc.to_csv(os.path.join(OUT, "table1_never_tested_by_characteristic.csv"), index=False)

# ---------------- survey-weighted logistic regression (inference) ----------------
Xc = sm.add_constant(Xd)
glm = sm.GLM(y, Xc, family=sm.families.Binomial(), freq_weights=None, var_weights=w)
res = glm.fit(cov_type="cluster", cov_kwds={"groups": g})
ci = res.conf_int()
ortab = pd.DataFrame({"aOR": np.exp(res.params), "lo95": np.exp(ci[0]), "hi95": np.exp(ci[1]), "p": res.pvalues}).round(3)
ortab.to_csv(os.path.join(OUT, "table2_weighted_logistic_adjusted_odds_ratios.csv"))

# ---------------- metrics ----------------
def wcal(yv, p, wv):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(yv, sm.add_constant(lp), family=sm.families.Binomial(), var_weights=wv).fit().params[1]
    citl = sm.GLM(yv, np.ones_like(lp), family=sm.families.Binomial(), offset=lp, var_weights=wv).fit().params[0]
    return citl, slope

def sens_at_spec(yv, p, wv, spec=0.80):
    fpr, tpr, _ = roc_curve(yv, p, sample_weight=wv)
    return float(np.interp(1 - spec, fpr, tpr))

def metrics(yv, p, wv):
    citl, slope = wcal(yv, p, wv)
    return {"ROC_AUC": roc_auc_score(yv, p, sample_weight=wv),
            "PR_AUC": average_precision_score(yv, p, sample_weight=wv),
            "Brier": float(np.average((p - yv) ** 2, weights=wv)),
            "Cal_intercept": citl, "Cal_slope": slope,
            "Sens_at_80pct_spec": sens_at_spec(yv, p, wv, 0.80),
            "Sens_at_90pct_spec": sens_at_spec(yv, p, wv, 0.90)}

def make_models():
    return {
        "Weighted logistic regression": LogisticRegression(C=1e4, max_iter=5000),
        "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3,
                                                            min_samples_leaf=40, l2_regularization=1.0, random_state=SEED),
    }

results = {k: [] for k in make_models()}
oof_store = {k: np.zeros((NREP, len(y))) for k in make_models()}
for r in range(NREP):
    gkf = GroupKFold(n_splits=K, shuffle=True, random_state=SEED + r)
    for name, mdl in make_models().items():
        oof = np.zeros(len(y))
        for tr, te in gkf.split(Xd, y, g):
            m = make_models()[name]
            m.fit(Xd.values[tr], y[tr], sample_weight=w[tr])
            oof[te] = m.predict_proba(Xd.values[te])[:, 1]
        oof_store[name][r] = oof
        results[name].append(metrics(y, oof, w))

summ = []
for name, lst in results.items():
    d = pd.DataFrame(lst)
    for col in d:
        summ.append([name, col, d[col].mean(), d[col].quantile(0.025), d[col].quantile(0.975)])
summ = pd.DataFrame(summ, columns=["model", "metric", "mean_over_repeats", "p2.5", "p97.5"]).round(3)
prev = float(np.average(y, weights=w))
summ.to_csv(os.path.join(OUT, "table3_cluster_cv_performance.csv"), index=False)


# ---------------- subgroup performance (fairness check; LR, mean OOF over repeats) ----------------
p_lr = oof_store["Weighted logistic regression"].mean(0)
sub = []
groups = {"Sex": np.where(df.gender == 1, "Male", "Female"), "Age group": X["age_group"].values,
          "Region": X["region"].values, "Country of origin": X["country_origin"].values}
for gname, gv in groups.items():
    for lev in sorted(pd.unique(gv)):
        m = gv == lev
        if y[m].sum() < 10 or (1 - y[m]).sum() < 10: continue
        sub.append([gname, lev, int(m.sum()), int(y[m].sum()),
                    round(float(np.average(y[m], weights=w[m])), 3), round(float(np.average(p_lr[m], weights=w[m])), 3),
                    round(roc_auc_score(y[m], p_lr[m], sample_weight=w[m]), 3),
                    round(average_precision_score(y[m], p_lr[m], sample_weight=w[m]), 3)])
pd.DataFrame(sub, columns=["subgroup", "level", "n", "n_never_tested", "observed_weighted", "mean_predicted_weighted",
                           "ROC_AUC", "PR_AUC"]).to_csv(os.path.join(OUT, "tableS2_subgroup_performance_LR.csv"), index=False)
# missingness of raw source variables
src = ["age", "region", "countryorigin_ru", "livetime_recode", "education", "wealthquintile", "married", "religion_ru",
       "work12mo", "hflast12mo", "sexever", "sex12months", "sexpartnersever", "everpregnant", "alcfreq", "chroniccond_i",
       "phq2scoreoverthree", "gad2scoreoverthree"]
miss = [[c, int((df[c].isna() | df[c].isin([-9, -8, 99])).sum())] for c in src]
pd.DataFrame(miss, columns=["source_variable", "n_missing_or_dont_know_or_refused"]).to_csv(os.path.join(OUT, "tableS3_missingness.csv"), index=False)
# decision thresholds for LR
thr = []
for t in [0.2, 0.3, 0.4, 0.5]:
    flag = p_lr >= t
    tp = np.sum(w * (flag & (y == 1))); fp = np.sum(w * (flag & (y == 0)))
    fn = np.sum(w * (~flag & (y == 1))); tn = np.sum(w * (~flag & (y == 0)))
    thr.append([t, round(float(np.average(flag, weights=w)), 3), round(tp / (tp + fn), 3), round(tn / (tn + fp), 3),
                round(tp / (tp + fp), 3), round(tn / (tn + fn), 3)])
pd.DataFrame(thr, columns=["threshold", "proportion_flagged", "sensitivity", "specificity", "PPV", "NPV"]).to_csv(
    os.path.join(OUT, "tableS4_thresholds_LR.csv"), index=False)

# ---------------- plots ----------------
cols = {"Weighted logistic regression": "#1f77b4", "Gradient boosting": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for name in results:
    p = oof_store[name].mean(0)
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w); ax[0].plot(fpr, tpr, color=cols[name], label=name)
    pr, rc, _ = precision_recall_curve(y, p, sample_weight=w); ax[1].plot(rc, pr, color=cols[name], label=name)
    bins = pd.qcut(p, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": y, "w": w, "b": bins}).groupby("b", observed=True).apply(
        lambda d: pd.Series({"pred": np.average(d.p, weights=d.w), "obs": np.average(d.y, weights=d.w)}))
    ax[2].plot(cal.pred, cal.obs, "o-", color=cols[name], label=name)
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set(title="ROC (cluster-CV)", xlabel="1 - specificity", ylabel="Sensitivity")
ax[1].axhline(prev, color="k", ls=":", lw=1, label=f"Prevalence {prev:.2f}"); ax[1].set(title="Precision-recall (cluster-CV)", xlabel="Recall", ylabel="Precision")
ax[2].plot([0, 1], [0, 1], "k:", lw=1); ax[2].set(title="Calibration by decile (cluster-CV)", xlabel="Predicted", ylabel="Observed (weighted)")
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig1_roc_pr_calibration.png"), dpi=200); plt.close()

# ---------------- SHAP for gradient boosting (full-data fit) ----------------
shap_ok = True
try:
    import shap
    gb = make_models()["Gradient boosting"].fit(Xd.values, y, sample_weight=w)
    expl = shap.Explainer(gb.predict_proba, shap.sample(Xd, 200, random_state=SEED), feature_names=list(Xd.columns))
    sv = expl(Xd.sample(800, random_state=SEED), silent=True)
    sv1 = sv[:, :, 1]
    imp = pd.Series(np.abs(sv1.values).mean(0), index=Xd.columns).sort_values(ascending=False)
    # aggregate dummies to the original variable
    agg = imp.groupby(lambda s: s.split(": ")[0]).sum().sort_values(ascending=False)
    agg.round(4).to_csv(os.path.join(OUT, "table4_shap_importance_by_variable.csv"), header=["mean_abs_SHAP"])
    plt.figure(); shap.plots.beeswarm(sv1, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_shap_beeswarm.png"), dpi=200, bbox_inches="tight"); plt.close()
except Exception as e:
    shap_ok = False; print("SHAP skipped:", e)

info = {"n": int(len(y)), "n_never_tested": int(y.sum()), "weighted_prevalence_never_tested": round(prev, 4),
        "clusters": int(len(np.unique(g))), "folds": K, "repeats": NREP, "n_dummy_predictors": int(Xd.shape[1]), "n_clusters_with_outcome": int(len(np.unique(g[y==1]))), "LR_intercept": float(res.params["const"])}
json.dump(info, open(os.path.join(OUT, "run_info.json"), "w"), indent=2)
print(json.dumps(info, indent=2)); print(summ.to_string(index=False)); print(ortab.to_string())
