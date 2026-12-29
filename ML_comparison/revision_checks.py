"""revision_checks.py

Additional analyses of the MSIE 2027 paper: the outcome cut-off, the PE items, the mediator BI, a linear reference
model and the stability of the SHAP ranking.

Put this file in the ML_comparison folder, next to drought_ml_comparison.py, and run from the project folder:

  python ML_comparison/revision_checks.py run       # fits the new models (about 50 min on two cores); cached, resumable
  python ML_comparison/revision_checks.py tables    # CSV tables from the cache (Tables 4 and 5 of the paper)
  python ML_comparison/revision_checks.py figure    # Figure 4 (SHAP values of BI and GOA by construct score)

Everything follows drought_ml_comparison.py: same 30 splits, grouping of identical answers, item screening inside the
training data, scaling, SMOTE, tuning grids, five inner folds, selection rule and SHAP settings. Two shortcuts save time
and do not change any result: each inner fold is preprocessed once instead of once per candidate, and the 200-tree
forests are read off the first 200 trees of the 500-tree forests, which are the same trees in scikit-learn.

Scenarios
  main    outcome PE3-PE7, mean >= 4.0 (RF, SVM, ANN come from drought_ml_comparison.py; only LR is fitted here)
  cutNN   same outcome items, cut-off NN/10 (3.6, 3.8, 4.2, 4.4)
  pe17    outcome from all seven PE items, mean >= 4.0
  pe12    outcome from PE1 and PE2 (measures already in place), mean >= 4.0
  nobi    main outcome, behavioral intention (BI) removed from the predictors
For pe17 and pe12 the item screening uses the matching outcome score.
"""
import itertools
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree._criterion import Entropy, Gini
from sklearn.tree._splitter import BestSplitter
from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drought_ml_comparison as M  # noqa: E402

CACHE, OUT = HERE / "outputs" / "cache", HERE / "outputs" / "revision"
SEEDS, MODELS = range(1, 31), ("RF", "SVM", "ANN", "LR")
SCENARIOS = ("main", "cut36", "cut38", "cut42", "cut44", "pe17", "pe12", "nobi")
LR_GRID = {"clf__C": [0.01, 0.1, 1, 10, 100]}


# ---------------------------------------------------------------------------------------------- scenarios
def scenario(name):
    d = M.load_data()
    X, y, g, rev, constructs = d["X"].copy(), d["y"], d["groups"], d["rev"], None
    if name.startswith("cut"):
        y = (d["pe"] >= float(name[3:]) / 10 - 1e-9).astype(int)
    elif name in ("pe17", "pe12"):
        pe = rev[[f"PE{i}" for i in (range(1, 8) if name == "pe17" else (1, 2))]].mean(axis=1)
        X[M.PE_COL] = pe
        y = (pe >= 4 - 1e-9).astype(int)
    elif name == "nobi":
        constructs = [c for c in M.CONFIG["predictors"] if c != "BI"]
    return X, y, g, constructs


# ---------------------------------------------------------------------------------------------- tuning
class _Fixed:
    """Stands in for RandomState in the tree splitter, which draws exactly one integer from it."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def randint(self, a, b):
        return self.v


_memo = {}


def _draws(seed, n, trees):
    """Bootstrap counts and splitter seed of each tree. They depend on the seed and n, not on the candidate."""
    if (seed, n, trees) not in _memo:
        _memo.clear()
        rs, top, out = np.random.RandomState(seed), np.iinfo(np.int32).max, []
        for _ in range(trees):
            s = rs.randint(top)
            out.append((np.bincount(_generate_sample_indices(s, n, n, None), minlength=n).astype(np.float64),
                        _Fixed(np.random.RandomState(s).randint(0, 2147483647))))
        _memo[(seed, n, trees)] = out
    return _memo[(seed, n, trees)]


def _forest_votes(Z, y, Zv, seed, criterion, max_depth, max_features, leaf, marks=(200, 500)):
    """Class probabilities on Zv after 200 and 500 trees, tree for tree what RandomForestClassifier builds."""
    Z, Zv = (np.asarray(a, dtype=np.float32, order="C") for a in (Z, Zv))
    n, p = Z.shape
    yy = np.ascontiguousarray(np.asarray(y).reshape(-1, 1), dtype=np.float64)
    mf = max(1, int(np.sqrt(p))) if max_features == "sqrt" else p
    md = np.iinfo(np.int32).max if max_depth is None else max_depth
    ncl, acc, out = np.array([2], dtype=np.intp), np.zeros((len(Zv), 2)), {}
    for i, (w, st) in enumerate(_draws(seed, n, max(marks)), 1):
        split = BestSplitter((Gini if criterion == "gini" else Entropy)(1, ncl), mf, leaf, 0.0, st, None)
        t = Tree(p, ncl, 1)
        DepthFirstTreeBuilder(split, max(2, 2 * leaf), leaf, 0.0, md, 0.0).build(t, Z, yy, w, None)
        acc += t.predict(Zv)[:, :2]
        if i in marks:
            out[i] = acc / i
    return out


def _tune(model, folds, seed):
    cand = list(ParameterGrid(LR_GRID if model == "LR" else M.param_grid(model)))
    S = np.zeros((len(cand), len(folds)))
    for j, (Z, y, Zv, yv) in enumerate(folds):
        if model != "RF":
            sc = StandardScaler().fit(Z)
            Z, Zv = sc.transform(Z), sc.transform(Zv)
        Zs, ys = SMOTE(k_neighbors=5, random_state=seed).fit_resample(Z, y)
        memo = {}
        for i, c in enumerate(cand):
            if model == "RF":
                k = tuple(c[f"clf__{x}"] for x in ("criterion", "max_depth", "max_features", "min_samples_leaf"))
                if k not in memo:
                    memo[k] = _forest_votes(Zs, ys, Zv, seed, *k)
                pred = memo[k][c["clf__n_estimators"]].argmax(1)
            else:
                base = {"SVM": SVC(max_iter=M.CONFIG["svm_max_iter"], random_state=seed),
                        "ANN": MLPClassifier(random_state=seed),
                        "LR": LogisticRegression(max_iter=5000, random_state=seed)}[model]
                pred = clone(base).set_params(**{k[5:]: v for k, v in c.items()}).fit(Zs, ys).predict(Zv)
            S[i, j] = f1_score(yv, pred, average="weighted", zero_division=0)
    m = np.average(S, axis=1)
    return cand[int(np.flatnonzero(m == m.max())[0])]


# ---------------------------------------------------------------------------------------------- one run
def fit_one(name, model, seed):
    warnings.filterwarnings("ignore")
    X, y, g, cons = scenario(name)
    cons = tuple(cons or M.CONFIG["predictors"])
    tr, te = M.stratified_group_split(y, g, M.CONFIG["test_size"], seed)
    assert not set(g.iloc[tr]) & set(g.iloc[te])
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], g.iloc[tr]
    folds = []
    for a, b in StratifiedGroupKFold(n_splits=M.CONFIG["inner_k"], shuffle=True, random_state=seed).split(Xtr, ytr, gtr):
        s = M.ItemScreener(constructs=cons).fit(Xtr.iloc[a])
        folds.append((s.transform(Xtr.iloc[a]), ytr.iloc[a], s.transform(Xtr.iloc[b]), ytr.iloc[b]))
    par = _tune(model, folds, seed)
    screen = M.ItemScreener(constructs=cons)
    pipe = M.make_pipeline(model, seed, screen) if model != "LR" else Pipeline(
        [("screen", screen), ("scale", StandardScaler()), ("smote", SMOTE(k_neighbors=5, random_state=seed)),
         ("clf", LogisticRegression(max_iter=5000, random_state=seed))])
    est = pipe.set_params(**par).fit(Xtr, ytr)
    pred = est.predict(Xte)
    score = est.predict_proba(Xte)[:, 1] if model != "SVM" else est.decision_function(Xte)
    larger = np.full(len(yte), int(ytr.mean() >= .5))
    r = {"seed": seed, "model": model, "test_idx": te.tolist(), "y_test": yte.values, "pred": pred, "score": score,
         "metrics": M.metrics(yte.values, pred, score),
         "train_f1_w": f1_score(ytr, est.predict(Xtr), average="weighted"),
         "base_f1_w": f1_score(yte, larger, average="weighted", zero_division=0),
         "best_params": {k[5:]: v for k, v in par.items()}, "kept_items": dict(est.named_steps["screen"].kept_)}
    if model != "LR":
        r.update(M.shap_for_run(est, model, Xtr, Xte))
    else:                                              # probability scale, 50 centroids of the training set, as for ANN
        import shap
        Ztr, Zte = est.named_steps["screen"].transform(Xtr), est.named_steps["screen"].transform(Xte)
        f = lambda Z: est.named_steps["clf"].predict_proba(est.named_steps["scale"].transform(pd.DataFrame(Z, columns=Ztr.columns)))[:, 1]
        v = shap.KernelExplainer(f, shap.kmeans(Ztr.values, 50)).shap_values(Zte.values, silent=True)
        r.update(shap_values=np.asarray(v), shap_X=Zte.values, shap_features=list(Zte.columns))
    return r


def path(name, model, seed):
    if name == "main" and model != "LR":
        return CACHE / f"main_{model}_t20_s{seed:02d}.joblib"
    return OUT / "cache" / f"{name}_{model}_{seed:02d}.joblib"


def _job(name, model, seed):
    p = path(name, model, seed)
    if not p.exists():
        joblib.dump(fit_one(name, model, seed), p, compress=3)


def run(n_jobs=2):
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    jobs = [(n, m, s) for n, m in itertools.product(SCENARIOS, MODELS) if not (n == "main" and m != "LR") for s in SEEDS]
    joblib.Parallel(n_jobs=n_jobs, batch_size=1, verbose=5)(joblib.delayed(_job)(*j) for j in jobs)


# ---------------------------------------------------------------------------------------------- tables, figure
def shares(runs):
    """Per split: each construct's share of the total mean |SHAP| (%), and its rank (1 = largest)."""
    per = np.array([np.abs(r["shap_values"]).mean(0) for r in runs])
    return pd.DataFrame(100 * per / per.sum(1, keepdims=True), columns=runs[0]["shap_features"]), np.array([rankdata(-p) for p in per])


def tables():
    perf, imp = [], []
    for n, m in itertools.product(SCENARIOS, MODELS):
        runs = [joblib.load(path(n, m, s)) for s in SEEDS]
        f = pd.DataFrame([r["metrics"] for r in runs])
        base = np.mean([f1_score(r["y_test"], np.full(len(r["y_test"]), int(np.mean(r["y_test"]) >= .5)), average="weighted", zero_division=0) for r in runs])
        perf.append({"scenario": n, "model": m, "baseline_f1_w": base, **{f"{k}_{s}": getattr(f[k], s)() for k in f for s in ("mean", "std")}})
        sh, rk = shares(runs)
        k, s = rk.shape[1], rk.sum(0)
        W = 12 * ((s - s.mean()) ** 2).sum() / (len(runs) ** 2 * (k ** 3 - k))
        for j, c in enumerate(sh):
            imp.append({"scenario": n, "model": m, "construct": c, "share_mean": sh[c].mean(), "share_sd": sh[c].std(), "splits_first": int((rk[:, j] == 1).sum()),
                        "splits_top2": int((rk[:, j] <= 2).sum()), "splits_top3": int((rk[:, j] <= 3).sum()), "kendall_W": W})
    pd.DataFrame(perf).round(4).to_csv(OUT / "performance.csv", index=False)
    pd.DataFrame(imp).round(4).to_csv(OUT / "shap_shares.csv", index=False)
    print(pd.DataFrame(perf).pivot(index="scenario", columns="model", values="f1_w_mean").loc[list(SCENARIOS), list(MODELS)].round(3).to_string())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "font.size": 7.5, "axes.linewidth": .6, "xtick.major.width": .6,
                         "ytick.major.width": .6, "axes.spines.top": False, "axes.spines.right": False})
    runs = [joblib.load(path("main", "RF", s)) for s in SEEDS]
    names = runs[0]["shap_features"]
    X, V = (np.vstack([r[k] for r in runs]) for k in ("shap_X", "shap_values"))
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(1, 2, figsize=(12.2 / 2.54, 4.2 / 2.54), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=.03, wspace=.04)
    for a, c in zip(ax, ("BI", "GOA")):
        x, v = X[:, names.index(c)], V[:, names.index(c)]
        a.axhline(0, color="#8a8a8a", lw=.6, ls=(0, (4, 3)), zorder=1)
        a.scatter(x + rng.uniform(-.03, .03, len(x)), v, s=5, color="#0072B2", alpha=.16, linewidths=0, zorder=2)
        if c == "BI":                                  # score intervals; GOA has 13 possible scores (mean of three items)
            b = np.array([1, 2, 2.5, 3, 3.5, 4, 4.25, 4.5, 4.75, 5.001])
            k = np.digitize(x, b) - 1
        else:
            k = np.round(x * 3).astype(int)
        m = np.array([(x[k == i].mean(), v[k == i].mean()) for i in np.unique(k) if (k == i).sum() >= 10])
        a.plot(*m.T, color="white", lw=3, zorder=3)
        a.plot(*m.T, color="#1a1a1a", lw=1.3, marker="o", ms=2.6, zorder=4)
        a.set(xlabel=f"{c} score (1\u20135)", xlim=(.9, 5.1), xticks=range(1, 6), ylim=(-.42, .45), yticks=[-.4, -.2, 0, .2, .4])
    ax[0].set_ylabel("SHAP value (contribution\nto the predicted P(High))")
    fig.savefig(OUT / "Figure4_SHAP_dependence.png", dpi=600, facecolor="white")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": run, "tables": tables, "figure": figure}[sys.argv[1] if len(sys.argv) > 1 else "tables"]()
