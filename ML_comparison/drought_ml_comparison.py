"""drought_ml_comparison.py

Predicting Somaliland residents' perceived effectiveness (PE) of drought preparedness from six extended
protection motivation theory (PMT) constructs with random forest (RF), support vector machine (SVM) and
artificial neural network (ANN) classifiers, explained with SHapley Additive exPlanations (SHAP).

  RQ1: Which of RF, SVM and ANN predicts PE best?
  RQ2: Which constructs contribute most to the predictions?

Usage (from the project folder)
  python ML_comparison/drought_ml_comparison.py --stage check        # Step 0: data checks
  python ML_comparison/drought_ml_comparison.py --selftest           # leakage and reproducibility tests
  python ML_comparison/drought_ml_comparison.py --stage run          # fit all models (cached, resumable)
  python ML_comparison/drought_ml_comparison.py --stage tables       # tables from the cache (no refitting)
  python ML_comparison/drought_ml_comparison.py --stage figures      # figures from the cache (no refitting)
  python ML_comparison/drought_ml_comparison.py --stage all
Option --out DIR sets the output folder (default: ML_comparison/outputs).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================================================
# CONFIG: every fixed definition of the study. Printed when the script starts.
# =============================================================================================================
ROOT = Path(__file__).resolve().parent.parent          # project folder holding the input files

CONFIG = {
    # ---- input files (only these are read; see README.md)
    "data_file": ROOT / "Book2.xlsx",
    "questionnaire_file": ROOT / "drought questionnaire.docx",
    "sem_file": ROOT / "Drought LAST RESULT.xlsx",
    "benito_pdf": ROOT / "F_effecting_D_SEM.pdf",
    # ---- constructs, in the Introduction's order and spelling: code -> (name, items)
    "constructs": {
        "GOA": ("Governmental and Organizational Response", [f"GOA{i}" for i in range(1, 6)]),
        "DA": ("drought awareness", [f"DA{i}" for i in range(1, 5)]),
        "EA": ("environmental awareness", [f"EA{i}" for i in range(1, 6)]),
        "TA": ("threat appraisal", [f"TA{i}" for i in range(1, 8)]),
        "CA": ("coping appraisal", [f"CA{i}" for i in range(1, 7)]),
        "BI": ("behavioral intention", [f"BI{i}" for i in range(1, 8)]),
        "PE": ("perceived effectiveness", [f"PE{i}" for i in range(1, 8)]),   # target only, never a feature
    },
    "predictors": ["GOA", "DA", "EA", "TA", "CA", "BI"],
    # ---- column headers: the seven threat-appraisal columns (1-based positions 5-11) are all headed "TA1"
    #      plus a line break; they are renamed by position to TA1-TA7 after checking they sit between DA4 and EA1
    "ta_positions_1based": (5, 11),
    # ---- items retained in the SEM of Benito et al. (2025), Table 3; used if the SmartPLS file is not available
    "sem_retained": {"DA": [1, 2, 3, 4], "EA": [1, 2, 3, 4, 5], "TA": [1, 2, 3, 4, 5, 6, 7], "CA": [1, 2, 3, 4, 5, 6],
                     "BI": [1, 2, 3, 4, 6]},
    # ---- old item codes in the SEM file -> new codes
    "old_to_new": {"DW": "DA", "CD": "EA", "THA": "TA"},
    # ---- coding: questionnaire runs Strongly agree (1) ... Strongly disagree (5); reverse once, x' = 6 - x
    "likert_max": 5,
    # ---- DA2 option 5 = "Not sure/not applicable": set to missing, replaced by the training-set median of DA2
    "da2_not_sure_raw": 5,
    # ---- target ("PE class" in Fig. 1)
    "target_items": [f"PE{i}" for i in range(3, 8)],
    "pe_threshold": 4.0,
    "class_names": {0: "Not high", 1: "High"},
    "expected_class_counts": {1: 176, 0: 78},
    # ---- groups: identical answers on all 41 items form one group
    "expected_distinct_patterns": 243,
    "expected_rows_in_duplicate_groups": 16,
    # ---- protocol
    "seeds": list(range(1, 31)),
    "test_size": 0.20,
    "supplementary_test_sizes": [0.30, 0.10],
    "inner_k": 5,
    "scoring": "f1_weighted",
    "screen_r_min": 0.20,
    "screen_p_max": 0.05,
    "smote_k_neighbors": 5,
    "svm_max_iter": 1_000_000,
    "models": ["RF", "SVM", "ANN"],
    "grids": {
        "RF": {"n_estimators": [200, 500], "criterion": ["gini", "entropy"], "max_depth": [3, 4, 6, None],
               "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", None]},
        "SVM": [{"kernel": ["linear"], "C": [0.1, 1, 10, 100]},
                {"kernel": ["rbf", "poly"], "degree": [3], "C": [0.1, 1, 10, 100],
                 "gamma": ["scale", 0.01, 0.1, 1]}],
        "ANN": {"hidden_layer_sizes": [(6,), (12,), (12, 6)], "activation": ["logistic", "relu", "tanh"],
                "solver": ["adam"], "alpha": [0.0001, 0.001, 0.01], "learning_rate_init": [0.001, 0.01],
                "max_iter": [150], "early_stopping": [True], "validation_fraction": [0.1]},
    },
    # ---- RQ2 and illustration
    "shap_background_k": 50,
    "alpha_min_runs_kept": 15,           # Cronbach's alpha and illustrative models: items kept in >= 15 of 30 runs
    "tree_depth_main": 3,
    "tree_depth_supplement": 4,
    "loss_curve_epochs": 150,
    "loss_curve_val_fraction": 0.10,
    "illustrative_seed": 1,
    # ---- figures
    "figure_dpi": 300,
    "figure_width_cm": 12.2,
    "font_pt": 8,
    # ---- citations used in captions and notes
    "cite": {"Benito": "(2025)", "Ong": "(2022)", "RF": "(Biau and Scornet, 2016)", "SVM": "(Du et al., 2024)",
             "ANN": "(Du et al., 2022)", "SHAP": "(Lundberg and Lee, 2017)", "Nadeau": "(Nadeau and Bengio, 2003)",
             "SMOTE": "(Chawla et al., 2002)"},
    "n_jobs": max(1, (os.cpu_count() or 2) - 2),
}
LIKERT_AGREE = ["Strongly agree", "Agree", "Neutral", "Disagree", "Strongly disagree"]
QUESTIONNAIRE_SECTIONS = {"A": "DA", "B": "TA", "C": "EA", "D": "GOA", "E": "PE", "F": "BI", "G": "CA"}
PE_COL = "__PE_score__"                   # helper column: used by ItemScreener.fit, dropped by transform
OKABE_ITO = {"orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
MODEL_COLORS = {"RF": OKABE_ITO["blue"], "SVM": OKABE_ITO["orange"], "ANN": OKABE_ITO["green"]}


def all_items():
    return [i for c in CONFIG["constructs"].values() for i in c[1]]


def predictor_items():
    return [i for c in CONFIG["predictors"] for i in CONFIG["constructs"][c][1]]


def config_text():
    def show(v):
        return str(v.relative_to(ROOT)) if isinstance(v, Path) else v
    return json.dumps({k: show(v) for k, v in CONFIG.items()}, indent=1, default=str)


# =============================================================================================================
# Logging and versions
# =============================================================================================================
class Log:
    def __init__(self, path: Path | None = None):
        self.lines, self.path = [], path

    def __call__(self, *parts):
        s = " ".join(str(p) for p in parts)
        print(s, flush=True)
        self.lines.append(s)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(s + "\n")

    def start(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")
        return self


def versions():
    import importlib.metadata as md
    out = {"python": platform.python_version()}
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "shap", "matplotlib", "joblib",
                "openpyxl", "python-docx", "pypdf"]:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def protocol_text():
    c = CONFIG
    return (f"k (inner CV folds) = {c['inner_k']}; scoring = {c['scoring']}; seeds = {c['seeds'][0]}-{c['seeds'][-1]} "
            f"({len(c['seeds'])} runs); main split = {round(100 * (1 - c['test_size']))}:{round(100 * c['test_size'])}; "
            f"supplementary splits = " + ", ".join(f"{round(100 * (1 - t))}:{round(100 * t)}"
                                                   for t in c["supplementary_test_sizes"])
            + f"\ngrids = {json.dumps(c['grids'], default=str)}")


# =============================================================================================================
# Loading
# =============================================================================================================
def read_raw(path: Path) -> tuple[pd.DataFrame, list]:
    """Raw answers (1-5, questionnaire coding) with renamed headers; also returns the original headers."""
    df = pd.read_excel(path)
    raw_headers = list(df.columns)
    cols = [str(c).strip() for c in raw_headers]
    a, b = CONFIG["ta_positions_1based"]
    ta_cols = cols[a - 1:b]
    assert cols[a - 2] == "DA4" and cols[b] == "EA1", f"TA block not between DA4 and EA1: {cols[a - 2]}, {cols[b]}"
    assert len(ta_cols) == 7 and all(c.startswith("TA1") for c in ta_cols), f"unexpected TA headers: {ta_cols}"
    cols[a - 1:b] = [f"TA{i}" for i in range(1, 8)]
    df.columns = cols
    assert sorted(cols) == sorted(all_items()), f"headers do not match CONFIG: {set(cols) ^ set(all_items())}"
    assert len(set(cols)) == len(cols), "duplicate headers after renaming"
    df = df[all_items()]                                    # CONFIG order
    assert df.notna().all().all(), "missing values"
    assert df.isin(range(1, 6)).all().all(), "values outside 1-5"
    return df.astype(int), raw_headers


def reverse_code(raw: pd.DataFrame) -> pd.DataFrame:
    """x' = 6 - x for every item. Applying it twice fails."""
    if raw.attrs.get("reverse_coded"):
        raise RuntimeError("reverse coding applied twice")
    rev = (CONFIG["likert_max"] + 1) - raw
    rev.attrs["reverse_coded"] = True
    return rev


def pe_score(rev: pd.DataFrame, items=None) -> pd.Series:
    assert rev.attrs.get("reverse_coded"), "PE score needs reverse-coded data"
    return rev[items or CONFIG["target_items"]].mean(axis=1)


def pe_class(score: pd.Series) -> pd.Series:
    return (score >= CONFIG["pe_threshold"] - 1e-9).astype(int)


def response_groups(raw: pd.DataFrame) -> pd.Series:
    """Group id per respondent: identical answers on all 41 items share one id."""
    key = raw.astype(str).agg("".join, axis=1)
    return pd.Series(pd.factorize(key)[0], index=raw.index, name="group")


def map_old_code(code: str) -> str:
    m = re.match(r"([A-Z]+)(\d+)", code)
    return CONFIG["old_to_new"].get(m.group(1), m.group(1)) + m.group(2)


def load_data() -> dict:
    """The single loader: reads Book2.xlsx, reverse-codes every item once, sets DA2 'Not sure' to missing and
    builds X (34 predictor items + PE helper column), y (PE class) and the response-pattern groups."""
    raw, raw_headers = read_raw(CONFIG["data_file"])
    rev = reverse_code(raw).astype(float)          # the only place where items are reversed
    rev.attrs["reverse_coded"] = True
    not_sure = raw["DA2"] == CONFIG["da2_not_sure_raw"]
    rev.loc[not_sure, "DA2"] = np.nan
    pe = pe_score(rev)
    y = pe_class(pe)
    groups = response_groups(raw)
    X = rev[predictor_items()].copy()
    X[PE_COL] = pe
    assert {1: int(y.sum()), 0: int((1 - y).sum())} == CONFIG["expected_class_counts"]
    assert groups.nunique() == CONFIG["expected_distinct_patterns"]
    return {"raw": raw, "raw_headers": raw_headers, "rev": rev, "X": X, "y": y, "pe": pe, "groups": groups,
            "n_not_sure": int(not_sure.sum())}


# =============================================================================================================
# Questionnaire, SEM file and Benito et al. Table 1
# =============================================================================================================
def parse_questionnaire(path: Path) -> pd.DataFrame:
    """Item wording and answer options, in questionnaire order, with new item codes."""
    import docx
    paras = [p.text.strip() for p in docx.Document(path).paragraphs]
    rows, section, cur = [], None, None
    for t in paras:
        if not t:
            continue
        m = re.match(r"Section ([A-G])\b", t)
        if m:
            section = QUESTIONNAIRE_SECTIONS[m.group(1)]
            continue
        m = re.match(r"(\d)\s*:?\s+(.*)", t)
        if m and section:
            cur = {"Item": f"{section}{m.group(1)}", "Wording": m.group(2).strip(), "Options": []}
            rows.append(cur)
            continue
        if cur is not None and section and t.lower() != "threat appraisal":
            opt = t.rstrip(".").strip()
            if opt == "Neutral Disagree":                     # two options typed on one line (TA2)
                cur["Options"] += ["Neutral", "Disagree"]
            elif not cur["Options"] or cur["Options"][-1] != opt:   # BI4 repeats "Strongly disagree"
                cur["Options"].append(opt)
    Q = pd.DataFrame(rows)
    assert sorted(Q["Item"]) == sorted(all_items()), f"questionnaire items differ: {set(Q['Item']) ^ set(all_items())}"
    return Q.set_index("Item").loc[all_items()].reset_index()


def sem_block(sem: pd.DataFrame, title: str) -> pd.DataFrame:
    """A table of the SmartPLS 'Complete' sheet: header row after the title, rows until the first blank line."""
    col1 = sem[1].fillna("").map(str).str.strip()
    start = col1[col1 == title].index[0]
    r = start + 1
    while sem.iloc[r, 1:].isna().all():
        r += 1
    header = sem.iloc[r]
    rows = []
    for i in range(r + 1, len(sem)):
        if sem.iloc[i, 1:].isna().all():
            break
        rows.append(sem.iloc[i])
    block = pd.DataFrame(rows)
    keep = [j for j in block.columns if pd.notna(header[j])]
    block = block[[1] + [j for j in keep if j != 1]]
    block.columns = ["row"] + [str(header[j]).strip() for j in keep if j != 1]
    return block.reset_index(drop=True)


def read_sem(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SEM-retained items (outer loadings, new codes) and the indicator data SmartPLS analyzed."""
    sem = pd.read_excel(path, sheet_name="Complete", header=None)
    L = sem_block(sem, "Outer Loadings")
    rows = []
    for _, x in L.iterrows():
        old = str(x["row"]).strip().rstrip("'")
        constructs = [c for c in L.columns[1:] if pd.notna(x[c])]
        assert len(constructs) == 1
        rows.append({"SEM item": str(x["row"]).strip(), "Old code": old, "New code": map_old_code(old),
                     "SEM construct": constructs[0], "Loading": float(x[constructs[0]])})
    D = sem_block(sem, "Indicator Data (Original)")
    D = D.drop(columns="row").rename(columns=lambda c: map_old_code(c.rstrip("'")))
    return pd.DataFrame(rows), D.astype(float)


def sem_predictor_items() -> tuple:
    """Sensitivity run: SEM-retained predictor items (codes mapped); GOA was not in the SEM model, so all of it."""
    if CONFIG["sem_file"].exists():
        sem_items, _ = read_sem(CONFIG["sem_file"])
        kept = set(sem_items["New code"])
    else:
        kept = {f"{c}{i}" for c, numbers in CONFIG["sem_retained"].items() for i in numbers}
    out = []
    for c in CONFIG["predictors"]:
        items = CONFIG["constructs"][c][1]
        out.append((c, tuple(items if c == "GOA" else [i for i in items if i in kept])))
    return tuple(out)


def benito_table1(pdf: Path) -> pd.DataFrame | None:
    """Table 1 of Benito et al. read from the PDF text (pypdf). Returns None without pypdf or the PDF."""
    if not pdf.exists():
        return None
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    reader = PdfReader(str(pdf))
    text = "\n".join(p.extract_text() or "" for p in reader.pages)
    m = re.search(r"Table 1\.\s*Descriptive statistics of the participants.*?(?=3\.2\.|Table 2\.)", text, re.S)
    if not m:
        raise RuntimeError("Table 1 not found in the PDF text")
    block = " ".join(m.group(0).split())
    licence = re.search(r"Creative Commons Attribution \(CC BY\) license", " ".join(text.split()))
    pat = re.compile(r"([A-Z0-9][^%]*?)\s+(\d{1,3})\s+(\d{1,3})%")
    rows, char = [], None
    body = block.split("Percentage %", 1)[-1]
    tidy = [(r"\s*years of age or above", " or above"), (r"\s*years of age", ""), (r"^\w+ Region\s*[—–-]\s*", ""),
            (r"^(Lower|Intermediate|Secondary) Education$", r"\1 education"),
            (r"^University/College education$", "University/college education")]
    for mm in pat.finditer(body):
        cat = mm.group(1).strip()
        head = re.match(r"(Gender|Age|Education|Region)\s+(.*)", cat)
        if head:
            char, cat = head.group(1), head.group(2)
        for a, b in tidy:                                   # shorter labels; the counts are unchanged
            cat = re.sub(a, b, cat)
        rows.append({"Characteristic": "Age (years)" if char == "Age" else char, "Category": cat,
                     "n": int(mm.group(2)), "%": int(mm.group(3))})
    T = pd.DataFrame(rows)
    T.attrs["licence_found"] = bool(licence)
    return T


# =============================================================================================================
# Item screening transformer
# =============================================================================================================
from sklearn.base import BaseEstimator, TransformerMixin                     # noqa: E402


class ItemScreener(TransformerMixin, BaseEstimator):
    """First step of every pipeline. fit(): on the training rows only, keeps the items whose correlation with the
    PE score (helper column) is r >= r_min with p < p_max; a construct that loses all its items keeps its item with
    the highest r. Missing DA2 answers are replaced by the training-set median. transform(): the construct scores
    (mean of the kept items) in the order of `constructs`; the PE helper column is dropped.
    screen=False keeps every candidate item (sensitivity run). `items` optionally restricts the candidates:
    a tuple of (construct, tuple_of_items)."""

    def __init__(self, constructs=tuple(CONFIG["predictors"]), r_min=CONFIG["screen_r_min"],
                 p_max=CONFIG["screen_p_max"], screen=True, items=None):
        self.constructs = constructs
        self.r_min = r_min
        self.p_max = p_max
        self.screen = screen
        self.items = items

    def _candidates(self) -> dict:
        given = dict(self.items) if self.items is not None else {}
        return {c: list(given.get(c, CONFIG["constructs"][c][1])) for c in self.constructs}

    def fit(self, X, y=None):
        from scipy.stats import pearsonr
        cand = self._candidates()
        cols = [i for c in cand.values() for i in c]
        Xi = X[cols].astype(float)
        self.medians_ = Xi.median()
        Xf = Xi.fillna(self.medians_)
        pe = X[PE_COL].astype(float).values
        self.r_, self.p_ = {}, {}
        for i in cols:
            v = Xf[i].values
            if np.std(v) == 0:
                self.r_[i], self.p_[i] = np.nan, np.nan
            else:
                r, p = pearsonr(v, pe)
                self.r_[i], self.p_[i] = float(r), float(p)
        self.kept_, self.fallback_ = {}, []
        for c, items in cand.items():
            if not self.screen:
                kept = list(items)
            else:
                kept = [i for i in items if self.r_[i] >= self.r_min and self.p_[i] < self.p_max]
                if not kept:
                    kept = [max(items, key=lambda i: -np.inf if np.isnan(self.r_[i]) else self.r_[i])]
                    self.fallback_.append(c)
            self.kept_[c] = kept
        self.n_features_out_ = len(cand)
        return self

    def transform(self, X):
        cols = [i for k in self.kept_.values() for i in k]
        Xf = X[cols].astype(float).fillna(self.medians_[cols])
        return pd.DataFrame({c: Xf[k].mean(axis=1) for c, k in self.kept_.items()}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.constructs), dtype=object)


# =============================================================================================================
# Splitting and pipelines
# =============================================================================================================
def stratified_group_split(y: pd.Series, groups: pd.Series, test_size: float, seed: int):
    """One stratified, group-aware split. Groups are class-pure (identical answers give identical PE), so the
    groups of each class are shuffled and added to the test set until it holds round(test_size * n_class) rows."""
    rng = np.random.default_rng(seed)
    y, groups = pd.Series(np.asarray(y)), pd.Series(np.asarray(groups))
    test_groups = []
    for c in sorted(y.unique()):
        g_c = groups[y == c]
        sizes = g_c.value_counts()
        assert groups[groups.isin(sizes.index)].index.equals(g_c.index), "a group spans both classes"
        target = int(round(test_size * len(g_c)))
        ids = np.array(sorted(sizes.index))
        rng.shuffle(ids)
        n = 0
        for g in ids:
            if n + sizes[g] <= target:
                test_groups.append(g)
                n += sizes[g]
            if n == target:
                break
    is_test = groups.isin(test_groups).values
    return np.where(~is_test)[0], np.where(is_test)[0]


def make_screener(kind: str, construct: str | None = None, sem_items=None, fixed_items=None) -> ItemScreener:
    if kind == "single":
        return ItemScreener(constructs=(construct,))
    if kind == "sens":
        return ItemScreener(screen=False, items=sem_items)
    if kind == "illustrative":
        return ItemScreener(screen=False, items=tuple((c, tuple(v)) for c, v in fixed_items.items()))
    return ItemScreener()


def make_pipeline(model: str, seed: int, screener: ItemScreener):
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    smote = SMOTE(k_neighbors=CONFIG["smote_k_neighbors"], random_state=seed)
    if model == "RF":        # no scaler: trees are scale-invariant and thresholds stay on the 1-5 scale
        return Pipeline([("screen", screener), ("smote", smote),
                         ("clf", RandomForestClassifier(random_state=seed, n_jobs=1))])
    if model == "SVM":
        return Pipeline([("screen", screener), ("scale", StandardScaler()), ("smote", smote),
                         ("clf", SVC(max_iter=CONFIG["svm_max_iter"], random_state=seed))])
    if model == "ANN":
        return Pipeline([("screen", screener), ("scale", StandardScaler()), ("smote", smote),
                         ("clf", MLPClassifier(random_state=seed))])
    raise ValueError(model)


def param_grid(model: str):
    g = CONFIG["grids"][model]
    pre = lambda d: {f"clf__{k}": v for k, v in d.items()}
    return [pre(d) for d in g] if isinstance(g, list) else pre(g)


def continuous_score(est, X) -> np.ndarray:
    """Score for ROC AUC: P(High) for RF and ANN, decision_function for SVM."""
    clf = est.named_steps["clf"] if hasattr(est, "named_steps") else est
    if hasattr(clf, "predict_proba") and not clf.__class__.__name__ == "SVC":
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)


def metrics(y_true, y_pred, score) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_w": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_w": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_w": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(y_true, score)}


def jsonable(v):
    if isinstance(v, tuple):
        return str(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def task_key(t: dict) -> str:
    extra = f"_{t['construct']}" if t.get("construct") else ""
    return f"{t['kind']}_{t['model']}{extra}_t{int(round(100 * t['test_size']))}_s{t['seed']:02d}"


# =============================================================================================================
# One run of one model: tune on the training set, evaluate once on the test set
# =============================================================================================================
def run_task(task: dict, data: dict, sem_items=None, n_jobs_inner: int = 1) -> dict:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    t0 = time.time()
    X, y, g = data["X"], data["y"], data["groups"]
    seed, model = task["seed"], task["model"]
    tr, te = stratified_group_split(y, g, task["test_size"], seed)
    assert not set(g.iloc[tr]) & set(g.iloc[te]), "a group spans training and test data"
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], g.iloc[tr]
    screener = make_screener(task["kind"], task.get("construct"), sem_items)
    pipe = make_pipeline(model, seed, screener)
    cv = StratifiedGroupKFold(n_splits=CONFIG["inner_k"], shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, param_grid(model), scoring=CONFIG["scoring"], cv=cv, refit=True, n_jobs=n_jobs_inner,
                      error_score="raise")
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*valid feature names.*")
        gs.fit(Xtr, ytr, groups=gtr)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in W)
    best = gs.best_estimator_
    pred = best.predict(Xte)
    assert len(pred) == len(te), "number of test predictions differs from number of test rows"
    score = continuous_score(best, Xte)
    res = {"task": task, "key": task_key(task), "train_idx": tr, "test_idx": te, "y_test": yte.values,
           "pred": pred, "score": score, "metrics": metrics(yte.values, pred, score),
           "train_f1_w": f1_score(ytr, best.predict(Xtr), average="weighted"),
           "majority_rate": float(max(yte.mean(), 1 - yte.mean())), "n_test": len(te), "n_train": len(tr),
           "test_fraction": len(te) / len(y), "test_share_high": float(yte.mean()),
           "best_params": {k.replace("clf__", ""): jsonable(v) for k, v in gs.best_params_.items()},
           "best_cv_score": float(gs.best_score_), "n_convergence_warnings": int(n_conv),
           "n_pred_classes": int(len(np.unique(pred)))}
    sc = best.named_steps["screen"]
    res["kept_items"] = {c: list(k) for c, k in sc.kept_.items()}
    res["outer_fallback"] = list(sc.fallback_)
    res["outer_r"] = dict(sc.r_)
    if model == "ANN":
        res["ann_n_iter"] = int(best.named_steps["clf"].n_iter_)
    # SMOTE check: rows before and after oversampling in the refitted pipeline
    from imblearn.over_sampling import SMOTE
    Z = sc.transform(Xtr)
    if "scale" in best.named_steps:
        Z = best.named_steps["scale"].transform(Z)
    Zs, ys = SMOTE(k_neighbors=CONFIG["smote_k_neighbors"], random_state=seed).fit_resample(Z, ytr)
    res["n_train_after_smote"] = int(len(ys))
    # screening fallbacks in the inner folds (identical for all models of a split; logged once per split)
    if task["kind"] in ("main", "ratio", "single") and (model == "RF" or task["kind"] == "single"):
        inner = []
        for f, (itr, _) in enumerate(cv.split(Xtr, ytr, gtr), 1):
            s = make_screener(task["kind"], task.get("construct")).fit(Xtr.iloc[itr])
            inner.append({"fold": f, "fallback": list(s.fallback_)})
        res["inner_fallback"] = inner
    if task.get("shap"):
        res.update(shap_for_run(best, model, Xtr, Xte))
    res["seconds"] = time.time() - t0
    return res


def shap_for_run(best, model: str, Xtr, Xte) -> dict:
    """SHAP values on the construct scores of the test rows (this run's fitted screener)."""
    import shap
    sc = best.named_steps["screen"]
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    clf = best.named_steps["clf"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "RF":
            sv = shap.TreeExplainer(clf).shap_values(Zte)
            sv = np.asarray(sv)
            sv = sv[:, :, 1] if sv.ndim == 3 else sv
            out_label = "P(High)"
        else:
            scaler = best.named_steps["scale"]
            if model == "SVM":
                f = lambda Z: clf.decision_function(scaler.transform(pd.DataFrame(Z, columns=Ztr.columns)))
                out_label = "SVM decision function"
            else:
                f = lambda Z: clf.predict_proba(scaler.transform(pd.DataFrame(Z, columns=Ztr.columns)))[:, 1]
                out_label = "P(High)"
            bg = shap.kmeans(Ztr.values, CONFIG["shap_background_k"])
            sv = np.asarray(shap.KernelExplainer(f, bg).shap_values(Zte.values, silent=True))
    return {"shap_values": sv, "shap_X": Zte.values, "shap_features": list(Zte.columns), "shap_output": out_label}


# =============================================================================================================
# Stage: run
# =============================================================================================================
def build_tasks() -> list[dict]:
    S, M, t = CONFIG["seeds"], CONFIG["models"], CONFIG["test_size"]
    tasks = [dict(kind="main", model=m, seed=s, test_size=t, shap=True) for m in M for s in S]
    tasks += [dict(kind="ratio", model=m, seed=s, test_size=ts) for ts in CONFIG["supplementary_test_sizes"]
              for m in M for s in S]
    tasks += [dict(kind="sens", model=m, seed=s, test_size=t) for m in M for s in S]
    tasks += [dict(kind="single", model="ANN", seed=s, test_size=t, construct=c) for c in CONFIG["predictors"]
              for s in S]
    order = {"RF": 0, "SVM": 2, "ANN": 1}
    return sorted(tasks, key=lambda d: (order[d["model"]], d["kind"] != "main"))


def run_and_cache(task, data, sem_items, cache: Path):
    import joblib
    res = run_task(task, data, sem_items)
    joblib.dump(res, cache / f"{res['key']}.joblib", compress=3)
    return res["key"], res["seconds"]


def stage_run(out: Path):
    import joblib
    log = Log(out / "logs" / "run.log").start()
    log("CONFIG\n" + config_text())
    log("VERSIONS " + json.dumps(versions()))
    log("PROTOCOL " + protocol_text())
    data = load_data()
    sem_items = sem_predictor_items()
    log("Sensitivity items (SEM-retained, GOA all): " + json.dumps(dict(sem_items)))
    log(f"DA2 'Not sure/not applicable' answers set to missing: {data['n_not_sure']}")
    y, g = data["y"], data["groups"]
    for ts in [CONFIG["test_size"]] + CONFIG["supplementary_test_sizes"]:
        log(f"\nSplits {round(100 * (1 - ts))}:{round(100 * ts)} (seed, n_test, test fraction, % High in train/test)")
        for s in CONFIG["seeds"]:
            tr, te = stratified_group_split(y, g, ts, s)
            assert not set(g.iloc[tr]) & set(g.iloc[te])
            log(f"  seed {s:2d}: n_test {len(te):3d}, fraction {len(te) / len(y):.3f}, High "
                f"{100 * y.iloc[tr].mean():.1f}% / {100 * y.iloc[te].mean():.1f}%")
    cache = out / "cache"
    tasks = [t for t in build_tasks() if not (cache / f"{task_key(t)}.joblib").exists()]
    log(f"\n{len(build_tasks())} tasks, {len(tasks)} still to run, n_jobs = {CONFIG['n_jobs']}")
    if tasks:
        from joblib import Parallel, delayed
        t0 = time.time()
        done = Parallel(n_jobs=CONFIG["n_jobs"], verbose=5)(delayed(run_and_cache)(t, data, sem_items, cache)
                                                             for t in tasks)
        log(f"fitted {len(done)} tasks in {(time.time() - t0) / 60:.1f} min")
    fit_illustrative(out, data, log)


def fit_illustrative(out: Path, data: dict, log: Log):
    """Illustrative models for Figs. 4-6: the most frequent complete configuration of each model, refitted on all
    254 respondents with a fixed item set (items kept in >= 15 of the 30 main training sets). Illustration only."""
    import joblib
    from imblearn.over_sampling import SMOTE
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    R = load_results(out)
    main = [r for r in R if r["task"]["kind"] == "main"]
    fixed = fixed_item_set(main)
    seed = CONFIG["illustrative_seed"]
    X, y, g = data["X"], data["y"], data["groups"]
    ill = {"fixed_items": fixed}
    for m in CONFIG["models"]:
        cfg, freq = modal_configuration([r for r in main if r["task"]["model"] == m])
        ill[m] = {"config": cfg, "freq": freq}
    # RF: refit on all respondents
    cfg = dict(ill["RF"]["config"])
    pipe = make_pipeline("RF", seed, make_screener("illustrative", fixed_items=fixed))
    pipe.set_params(**{f"clf__{k}": v for k, v in cfg.items()})
    pipe.fit(X, y)
    ill["RF"]["model"] = pipe
    ill["RF"]["n_after_smote"] = int(2 * y.sum())
    # ANN loss curve: group-aware 90:10 split, SMOTE on the 90% only, partial_fit epoch by epoch
    cfg = dict(ill["ANN"]["config"])
    tr, va = stratified_group_split(y, g, CONFIG["loss_curve_val_fraction"], seed)
    sc = make_screener("illustrative", fixed_items=fixed).fit(X.iloc[tr])
    scaler = StandardScaler().fit(sc.transform(X.iloc[tr]))
    Ztr = scaler.transform(sc.transform(X.iloc[tr]))
    Zva = scaler.transform(sc.transform(X.iloc[va]))
    Zs, ys = SMOTE(k_neighbors=CONFIG["smote_k_neighbors"], random_state=seed).fit_resample(Ztr, y.iloc[tr])
    net = MLPClassifier(hidden_layer_sizes=eval(cfg["hidden_layer_sizes"]) if isinstance(cfg["hidden_layer_sizes"], str)
                        else cfg["hidden_layer_sizes"], activation=cfg["activation"], solver="adam",
                        alpha=cfg["alpha"], learning_rate_init=cfg["learning_rate_init"], random_state=seed)
    tl, vl = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ep in range(CONFIG["loss_curve_epochs"]):
            net.partial_fit(Zs, ys, classes=[0, 1])
            tl.append(log_loss(ys, net.predict_proba(Zs)))
            vl.append(log_loss(y.iloc[va], net.predict_proba(Zva), labels=[0, 1]))
    ill["ANN"].update({"train_loss": tl, "val_loss": vl, "best_epoch": int(np.argmin(vl)) + 1,
                       "n_train": len(tr), "n_val": len(va), "n_train_after_smote": int(len(ys))})
    joblib.dump(ill, out / "cache" / "illustrative.joblib", compress=3)
    log("Illustrative models: " + json.dumps({m: {"config": ill[m]["config"], "freq": ill[m]["freq"]}
                                             for m in CONFIG["models"]}, default=str))
    log("Fixed item set for illustration: " + json.dumps(fixed))


def load_results(out: Path) -> list[dict]:
    import joblib
    return [joblib.load(p) for p in sorted((out / "cache").glob("*.joblib")) if p.name != "illustrative.joblib"]


def fixed_item_set(main: list[dict]) -> dict:
    """Items kept in >= alpha_min_runs_kept of the 30 main training sets (counted on one model's runs)."""
    rf = [r for r in main if r["task"]["model"] == "RF"]
    cnt = Counter(i for r in rf for k in r["kept_items"].values() for i in k)
    out = {}
    for c in CONFIG["predictors"]:
        kept = [i for i in CONFIG["constructs"][c][1] if cnt[i] >= CONFIG["alpha_min_runs_kept"]]
        if not kept:                                   # never empty: fall back to the most often kept item
            kept = [max(CONFIG["constructs"][c][1], key=lambda i: cnt[i])]
        out[c] = kept
    return {c: list(v) for c, v in out.items()}


def modal_configuration(runs: list[dict]):
    """Most frequent complete hyperparameter configuration; ties broken by the mean inner-CV score."""
    keys = [json.dumps(r["best_params"], sort_keys=True) for r in runs]
    cnt = Counter(keys)
    top = max(cnt.values())
    tied = [k for k, v in cnt.items() if v == top]
    score = {k: np.mean([r["best_cv_score"] for r, kk in zip(runs, keys) if kk == k]) for k in tied}
    best = max(tied, key=lambda k: score[k])
    cfg = json.loads(best)
    if "hidden_layer_sizes" in cfg and isinstance(cfg["hidden_layer_sizes"], str):
        cfg["hidden_layer_sizes"] = tuple(int(v) for v in re.findall(r"\d+", cfg["hidden_layer_sizes"]))
    return cfg, top


# =============================================================================================================
# Self-tests
# =============================================================================================================
def selftest(out: Path):
    log = Log(out / "logs" / "selftest.log").start()
    log("VERSIONS " + json.dumps(versions()))
    data = load_data()
    X, y, g = data["X"], data["y"], data["groups"]
    seed = 1
    # (i) changing the test rows does not change the items kept by the screener
    tr, te = stratified_group_split(y, g, CONFIG["test_size"], seed)
    Xmod = X.copy()
    rng = np.random.default_rng(99)
    Xmod.iloc[te, :-1] = rng.integers(1, 6, size=(len(te), X.shape[1] - 1))
    Xmod.iloc[te, -1] = rng.uniform(1, 5, size=len(te))
    a = ItemScreener().fit(X.iloc[tr])
    b = ItemScreener().fit(Xmod.iloc[tr])
    r1 = run_task(dict(kind="main", model="RF", seed=seed, test_size=CONFIG["test_size"]), data, n_jobs_inner=-1)
    data_mod = dict(data, X=Xmod)
    r2 = run_task(dict(kind="main", model="RF", seed=seed, test_size=CONFIG["test_size"]), data_mod, n_jobs_inner=-1)
    ok1 = a.kept_ == b.kept_ and r1["kept_items"] == r2["kept_items"] and r1["best_params"] == r2["best_params"]
    log(f"(i) screener ignores test rows: {'PASS' if ok1 else 'FAIL'} (kept items and selected settings identical "
        f"after replacing all {len(te)} test rows with random values)")
    # (ii) no group appears in both training and test data
    bad = 0
    for ts in [CONFIG["test_size"]] + CONFIG["supplementary_test_sizes"]:
        for s in CONFIG["seeds"]:
            tr_, te_ = stratified_group_split(y, g, ts, s)
            bad += bool(set(g.iloc[tr_]) & set(g.iloc[te_]))
    log(f"(ii) no group in both training and test data (90 splits): {'PASS' if bad == 0 else 'FAIL'}")
    # (iii) SMOTE enlarges the training data and leaves the test data unchanged
    ok3 = True
    for m in CONFIG["models"]:
        pipe = make_pipeline(m, seed, ItemScreener())
        Xt, yt = X.iloc[tr], y.iloc[tr]
        steps = pipe.steps
        Z = steps[0][1].fit_transform(Xt)
        if steps[1][0] == "scale":
            Z = steps[1][1].fit_transform(Z)
        sm = [s for n, s in steps if n == "smote"][0]
        Zs, ys = sm.fit_resample(Z, yt)
        pipe.fit(Xt, yt)
        n_pred = len(pipe.predict(X.iloc[te]))
        cond = len(ys) > len(yt) and ys.mean() == 0.5 and n_pred == len(te)
        ok3 &= cond
        log(f"(iii) {m}: training rows {len(yt)} -> {len(ys)} after SMOTE (High share {yt.mean():.3f} -> "
            f"{ys.mean():.3f}); test predictions {n_pred} = test rows {len(te)}: {'PASS' if cond else 'FAIL'}")
    # (iv) rerunning seed 1 reproduces identical metrics
    ok4 = True
    for m in CONFIG["models"]:
        t = dict(kind="main", model=m, seed=seed, test_size=CONFIG["test_size"])
        a_, b_ = run_task(t, data, n_jobs_inner=-1), run_task(t, data, n_jobs_inner=-1)
        same = a_["metrics"] == b_["metrics"] and a_["best_params"] == b_["best_params"]
        ok4 &= same
        log(f"(iv) {m} seed 1 rerun identical: {'PASS' if same else 'FAIL'} " +
            json.dumps({k: round(v, 3) for k, v in a_["metrics"].items()}))
    allok = ok1 and bad == 0 and ok3 and ok4
    log("SELFTEST " + ("PASSED" if allok else "FAILED"))
    if not allok:
        sys.exit(1)


# =============================================================================================================
# Summaries shared by tables and figures (read from the cache; nothing is refitted)
# =============================================================================================================
METRICS = ["accuracy", "precision_w", "recall_w", "f1_w", "balanced_accuracy", "f1_macro", "roc_auc"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision_w": "Precision (weighted)", "recall_w": "Recall (weighted)",
                 "f1_w": "F1 (weighted)", "balanced_accuracy": "Balanced accuracy", "f1_macro": "F1 (macro)",
                 "roc_auc": "ROC AUC", "train_f1_w": "Training F1 (weighted)", "gap": "Train–test gap (F1 w)"}


def results_frame(R: list[dict]) -> pd.DataFrame:
    rows = []
    for r in R:
        t = r["task"]
        rows.append({"kind": t["kind"], "model": t["model"], "seed": t["seed"], "test_size": t["test_size"],
                     "construct": t.get("construct"), **r["metrics"], "train_f1_w": r["train_f1_w"],
                     "gap": r["train_f1_w"] - r["metrics"]["f1_w"], "majority_rate": r["majority_rate"],
                     "n_test": r["n_test"], "n_train": r["n_train"], "n_pred_classes": r["n_pred_classes"],
                     "n_conv": r["n_convergence_warnings"], "best_cv": r["best_cv_score"],
                     "test_key": ",".join(map(str, r["test_idx"]))})
    return pd.DataFrame(rows)


def f3(v: float) -> str:
    """3 decimals with a true minus sign; never prints -0.000."""
    s = f"{v:.3f}"
    return "0.000" if s == "-0.000" else s.replace("-", "−")


def mean_sd(s: pd.Series) -> str:
    return f"{f3(s.mean())} ± {f3(s.std(ddof=1))}"


def corrected_t(d: np.ndarray, n_test: float, n_train: float):
    """Corrected resampled t-test (Nadeau & Bengio): variance inflated by (1/J + n_test/n_train)."""
    from scipy import stats
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(t), float(p)


def summarize(out: Path) -> dict:
    R = load_results(out)
    F = results_frame(R)
    main = F[F.kind == "main"]
    S = {"R": R, "F": F}
    perf = {}
    for m in CONFIG["models"]:
        d = main[main.model == m]
        perf[m] = {k: {"mean": float(d[k].mean()), "sd": float(d[k].std(ddof=1))} for k in METRICS + ["train_f1_w", "gap"]}
        perf[m]["runs_above_rate"] = int((d.accuracy > d.majority_rate).sum())
        perf[m]["runs_equal_rate"] = int(np.isclose(d.accuracy, d.majority_rate).sum())
        perf[m]["mean_acc_minus_rate"] = float((d.accuracy - d.majority_rate).mean())
        perf[m]["n_conv"] = int(d.n_conv.sum())
    S["perf"] = perf
    maj = main[main.model == "RF"].sort_values("seed")
    S["majority"] = {"per_run": maj[["seed", "n_test", "majority_rate"]].to_dict("records"),
                     "mean": float(maj.majority_rate.mean()), "min": float(maj.majority_rate.min()),
                     "max": float(maj.majority_rate.max())}
    # paired differences and corrected resampled t-test
    pw = []
    n_te, n_tr = main.n_test.mean(), main.n_train.mean()
    for a, b in [("RF", "SVM"), ("RF", "ANN"), ("SVM", "ANN")]:
        A = main[main.model == a].set_index("seed").sort_index()
        B = main[main.model == b].set_index("seed").sort_index()
        assert (A.test_key == B.test_key).all(), "models were not compared on the same splits"
        for k in METRICS + ["train_f1_w"]:
            d = (A[k] - B[k]).values
            tt, p = corrected_t(d, n_te, n_tr)
            pw.append({"Metric": k, "Comparison": f"{a} − {b}", "Mean difference": d.mean(), "SD": d.std(ddof=1),
                       "Corrected t (df = 29)": tt, "p": p})
    S["pairwise"] = pd.DataFrame(pw)
    ranking = sorted(CONFIG["models"], key=lambda m: -perf[m]["f1_w"]["mean"])
    best, second = ranking[0], ranking[1]
    pr = S["pairwise"]
    sel = pr[(pr.Metric == "f1_w") & pr.Comparison.isin([f"{best} − {second}", f"{second} − {best}"])].iloc[0]
    gap = perf[best]["f1_w"]["mean"] - perf[second]["f1_w"]["mean"]
    S["best"] = {"rule": "highest mean weighted F1 (fixed in advance)", "best": best, "second": second,
                 "gap_to_second": float(gap), "sd_paired_difference": float(sel["SD"]),
                 "similar": bool(gap < sel["SD"]), "ranking": ranking}
    # SD checks
    sd0 = [(m, k) for m in CONFIG["models"] for k in METRICS if round(perf[m][k]["sd"], 3) == 0]
    S["sd_checks"] = {"sd_zero": sd0, "unique_test_sets": int(main[main.model == "RF"].test_key.nunique()),
                      "constant_prediction_runs": {m: int((main[main.model == m].n_pred_classes < 2).sum())
                                                   for m in CONFIG["models"]},
                      "same_splits_all_models": bool(main.groupby("seed").test_key.nunique().eq(1).all())}
    # hyperparameters
    hp = []
    for m in CONFIG["models"]:
        runs = [r for r in R if r["task"]["kind"] == "main" and r["task"]["model"] == m]
        g = CONFIG["grids"][m]
        grids = g if isinstance(g, list) else [g]
        tuned = {p for gg in grids for p, v in gg.items() if len(v) > 1}     # single-valued settings are fixed
        params = [p for p in sorted({k for r in runs for k in r["best_params"]}) if p in tuned]
        for p in params:
            vals = Counter(str(r["best_params"][p]) for r in runs if p in r["best_params"])
            v, n = vals.most_common(1)[0]
            hp.append({"Model": m, "Hyperparameter": p, "Modal value": v, "Frequency (of 30)": n,
                       "All selected": "; ".join(f"{k} ({c})" for k, c in vals.most_common())})
        cfg, n = modal_configuration(runs)
        shown = ", ".join(f"{k} = {v}" for k, v in cfg.items() if k in tuned)
        hp.append({"Model": m, "Hyperparameter": "most frequent complete configuration",
                   "Modal value": shown, "Frequency (of 30)": n, "All selected": ""})
    S["hyper"] = pd.DataFrame(hp)
    # SHAP: pooled test rows per model
    shap_imp = {}
    for m in CONFIG["models"]:
        runs = [r for r in R if r["task"]["kind"] == "main" and r["task"]["model"] == m]
        sv = np.vstack([r["shap_values"] for r in runs])
        imp = pd.Series(np.abs(sv).mean(axis=0), index=runs[0]["shap_features"])
        shap_imp[m] = {"mean_abs": imp, "rank": imp.rank(ascending=False, method="min").astype(int),
                       "values": sv, "X": np.vstack([r["shap_X"] for r in runs]),
                       "features": runs[0]["shap_features"], "output": runs[0]["shap_output"]}
    S["shap"] = shap_imp
    # single-factor ranking
    sf = F[F.kind == "single"]
    sfr = sf.groupby("construct").agg(acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                      bal=("balanced_accuracy", "mean"), bal_sd=("balanced_accuracy", "std"),
                                      auc=("roc_auc", "mean"), maj=("majority_rate", "mean"))
    sfr = sfr.loc[CONFIG["predictors"]]
    sfr["rank"] = sfr["acc"].rank(ascending=False, method="min").astype(int)
    S["single"] = sfr
    from scipy.stats import spearmanr
    br = shap_imp[best]["rank"].loc[CONFIG["predictors"]]
    rho, prho = spearmanr(br.values, sfr["rank"].values)
    S["spearman"] = {"rho": float(rho), "p": float(prho), "best_model": best,
                     "disagreements": {c: {"shap_rank": int(br[c]), "single_rank": int(sfr.loc[c, "rank"])}
                                       for c in CONFIG["predictors"] if br[c] != sfr.loc[c, "rank"]}}
    # ratios and sensitivity
    S["ratios"] = F[F.kind.isin(["main", "ratio"])]
    S["sens"] = F[F.kind == "sens"]
    # screening: % of the 30 main training sets in which each item was kept; fallback log
    rf_main = [r for r in R if r["task"]["kind"] == "main" and r["task"]["model"] == "RF"]
    cnt = Counter(i for r in rf_main for k in r["kept_items"].values() for i in k)
    S["kept_pct"] = {i: 100 * cnt[i] / len(rf_main) for i in predictor_items()}
    fb = []
    for r in R:
        t = r["task"]
        if "inner_fallback" not in r:
            continue
        label = t.get("construct") or "all"
        for c in r["outer_fallback"]:
            fb.append({"kind": t["kind"], "test_size": t["test_size"], "seed": t["seed"], "screen": label,
                       "fold": "outer", "construct": c})
        for f in r["inner_fallback"]:
            for c in f["fallback"]:
                fb.append({"kind": t["kind"], "test_size": t["test_size"], "seed": t["seed"], "screen": label,
                           "fold": f"inner {f['fold']}", "construct": c})
    S["fallbacks"] = pd.DataFrame(fb, columns=["kind", "test_size", "seed", "screen", "fold", "construct"])
    # confusion matrix of the best model, summed over the 30 test sets
    from sklearn.metrics import confusion_matrix
    rb = [r for r in R if r["task"]["kind"] == "main" and r["task"]["model"] == best]
    S["confusion"] = sum(confusion_matrix(r["y_test"], r["pred"], labels=[0, 1]) for r in rb)
    S["ann_epochs"] = [r["ann_n_iter"] for r in R if r["task"]["kind"] == "main" and r["task"]["model"] == "ANN"]
    return S


# =============================================================================================================
# Stage: tables
# =============================================================================================================
def cronbach_alpha(df: pd.DataFrame) -> float:
    df = df.dropna()
    k = df.shape[1]
    if k < 2:
        return np.nan
    return float(k / (k - 1) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1)))


def stage_tables(out: Path, S: dict | None = None):
    from scipy.stats import pearsonr
    log = Log(out / "logs" / "tables.log").start()
    S = S or summarize(out)
    data = load_data()
    rev, pe = data["rev"], data["pe"]
    tabdir = out / "tables"
    md_parts, numbers = [], {}
    cite = CONFIG["cite"]

    def save(name, caption, df, notes=""):
        df.to_csv(tabdir / f"{name}.csv", index=False, encoding="utf-8-sig")
        md_parts.append(f"**{caption}**\n\n{md(df)}\n" + (f"\n{notes}\n" if notes else ""))
        log(f"wrote {name}.csv")

    # ---------------- Table 1: demographics from Benito et al. (2025)
    T1 = benito_table1(CONFIG["benito_pdf"])
    if T1 is None:
        md_parts.append("**Table 1. Respondent demographics.** NOT BUILT: this table needs the package pypdf and the "
                        "PDF of Benito et al. (2025).\n")
        log("Table 1 skipped: pypdf or the PDF of Benito et al. (2025) is missing")
    else:
        sums = T1.groupby("Characteristic", sort=False)["n"].sum()
        off = sums[sums != len(rev)]
        for c, v in off.items():
            log(f"Table 1: published counts for {c} sum to {v}, not {len(rev)}; reproduced as published")
        save("Table1_demographics", "Table 1. Respondent demographics (n = 254).", T1,
             f"Source: reproduced from Table 1 of Benito et al. {cite['Benito']}, published under a Creative Commons "
             f"Attribution (CC BY 4.0) license" + ("" if T1.attrs.get("licence_found") else " [licence line not found "
                                                                                       "in the PDF text: check]") + ". "
             + "".join(f"The published {c.lower()} counts sum to {v}, one fewer than the sample; they are reproduced "
                       f"as published. " if len(rev) - v == 1 else
                       f"The published {c.lower()} counts sum to {v}; they are reproduced as published. "
                       for c, v in off.items()))
    # ---------------- Table 2: constructs and items
    Q = parse_questionnaire(CONFIG["questionnaire_file"]).set_index("Item")
    keep15 = {i for i, v in S["kept_pct"].items() if v >= 100 * CONFIG["alpha_min_runs_kept"] / 30}
    rows = []
    for c, (name, items) in CONFIG["constructs"].items():
        if c == "PE":
            a = cronbach_alpha(rev[CONFIG["target_items"]])
        else:
            a = cronbach_alpha(rev[[i for i in items if i in keep15]])
        for j, i in enumerate(items):
            if c == "PE":
                r_, p_, kept = "", "", ("target (PE score)" if i in CONFIG["target_items"] else "not used")
            else:
                ok = rev[i].notna()
                rr, pp = pearsonr(rev.loc[ok, i], pe[ok])
                r_, p_ = f"{rr:.3f}", ("< 0.001" if pp < 0.001 else f"{pp:.3f}")
                kept = f"{S['kept_pct'][i]:.0f}"
            rows.append({"Construct": f"{c} ({name})" if j == 0 else "", "Item": i, "Wording": Q.loc[i, "Wording"],
                         "r with PE score": r_, "p": p_, "Kept (% of 30 training sets)": kept,
                         "Cronbach's alpha": ("–" if np.isnan(a) else f"{a:.3f}") if j == 0 else ""})
    save("Table2_constructs_items", "Table 2. Constructs, items, item–PE correlations and item screening.",
         pd.DataFrame(rows),
         "Wording as in the questionnaire. r and p: Pearson correlation with the PE score (mean of PE3–PE7, after "
         "reverse coding), full sample, descriptive only (DA2: 252 valid answers; 2 'Not sure/not applicable' "
         "answers excluded). Kept: share of the 30 training sets (80:20) in which screening kept the item "
         "(r ≥ 0.20, p < 0.05 within the training rows). Cronbach's alpha: items kept in at least 15 of the 30 "
         "runs (PE: PE3–PE7); '–' if fewer than two items.")
    # ---------------- Table 3: grids and selected values
    H = S["hyper"]
    rows = []
    for m in CONFIG["models"]:
        g = CONFIG["grids"][m]
        grids = g if isinstance(g, list) else [g]
        hm = H[H.Model == m].set_index("Hyperparameter")
        for p in hm.index:
            if p == "most frequent complete configuration":
                continue
            vals = sorted({str(v) for gg in grids for v in gg.get(p, [])}, key=str)
            rows.append({"Model": m, "Hyperparameter": p, "Values tried": "{" + ", ".join(vals) + "}",
                         "Modal value": hm.loc[p, "Modal value"], "Frequency (of 30)": int(hm.loc[p, "Frequency (of 30)"])})
        rows.append({"Model": m, "Hyperparameter": "most frequent complete configuration", "Values tried": "",
                     "Modal value": hm.loc["most frequent complete configuration", "Modal value"],
                     "Frequency (of 30)": int(hm.loc["most frequent complete configuration", "Frequency (of 30)"])})
    save("Table3_hyperparameters", "Table 3. Hyperparameter grids and selected values (30 runs).", pd.DataFrame(rows),
         f"Selected by 5-fold stratified group cross-validation on each training set (weighted F1). SVM: linear "
         f"kernel with C only; RBF and polynomial (degree 3) kernels with C and gamma. ANN: MLPClassifier with Adam, "
         f"at most 150 epochs, early stopping on a 10% validation subset. RF {cite['RF']}, SVM {cite['SVM']}, ANN "
         f"{cite['ANN']}.")
    # ---------------- Table 4: performance (RQ1)
    P, mj, B = S["perf"], S["majority"], S["best"]
    main = S["F"][S["F"].kind == "main"]
    rows = []
    for m in CONFIG["models"]:
        d = main[main.model == m]
        rows.append({"Model": m, **{METRIC_LABELS[k]: mean_sd(d[k]) for k in METRICS + ["train_f1_w", "gap"]},
                     "Runs above majority rate (of 30)": P[m]["runs_above_rate"]})
    save("Table4_performance", "Table 4. Performance of RF, SVM and ANN on the 30 test sets (mean ± SD).",
         pd.DataFrame(rows),
         f"Majority-class rate (share of High in each test set): mean {mj['mean']:.3f} (range {mj['min']:.3f}–"
         f"{mj['max']:.3f}); per-run values in Table S4. Best-model rule, fixed in advance: highest mean weighted "
         f"F1. {B['best']} ranked first; its lead over {B['second']} ({B['gap_to_second']:.3f}) is "
         + ("smaller" if B["similar"] else "larger")
         + f" than one SD of their paired difference ({B['sd_paired_difference']:.3f}), so the models "
         + ("perform similarly." if B["similar"] else "differ by more than the run-to-run variation.")
         + " Training F1 is shown only to judge overfitting.")
    # ---------------- Table 5: construct contributions (RQ2)
    sh, sf, sp = S["shap"], S["single"], S["spearman"]
    rows = []
    for c in CONFIG["predictors"]:
        row = {"Construct": c}
        for m in CONFIG["models"]:
            row[f"Mean |SHAP| {m}"] = f"{sh[m]['mean_abs'][c]:.3f}"
            row[f"Rank {m}"] = int(sh[m]["rank"][c])
        row["Single-factor accuracy"] = f"{sf.loc[c, 'acc']:.3f} ± {sf.loc[c, 'acc_sd']:.3f}"
        row["Single-factor balanced accuracy"] = f"{sf.loc[c, 'bal']:.3f} ± {sf.loc[c, 'bal_sd']:.3f}"
        row["Single-factor rank"] = int(sf.loc[c, "rank"])
        rows.append(row)
    dis = "; ".join(f"{c} (SHAP {v['shap_rank']}, single-factor {v['single_rank']})" for c, v in sp["disagreements"].items())
    save("Table5_construct_contributions", "Table 5. Construct contributions: mean |SHAP| per model and single-factor "
         "ANN ranking (30 runs).", pd.DataFrame(rows),
         f"SHAP {cite['SHAP']} on the construct scores of the pooled test rows (TreeExplainer for RF; KernelExplainer "
         f"with a 50-centroid k-means background for SVM and ANN). Units: P(High) for RF and ANN, the decision "
         f"function for SVM, so magnitudes are comparable within a model and ranks across models. Single-factor "
         f"ranking as in Ong et al. {cite['Ong']}: an ANN trained on one construct (same splits and grid), ranked by "
         f"mean test accuracy. Spearman's rho between the {sp['best_model']} SHAP ranking and the single-factor "
         f"ranking: {sp['rho']:.3f}. Disagreements: {dis or 'none'}.")
    # ---------------- Supplementary tables
    RT = S["ratios"]
    rows = []
    for ts in sorted(RT.test_size.unique(), reverse=True):
        for m in CONFIG["models"]:
            d = RT[(RT.test_size == ts) & (RT.model == m)]
            rows.append({"Split": f"{round(100 * (1 - ts))}:{round(100 * ts)}", "Model": m,
                         "n test (mean)": f"{d.n_test.mean():.1f}", "Majority rate": f"{d.majority_rate.mean():.3f}",
                         **{METRIC_LABELS[k]: mean_sd(d[k]) for k in ["accuracy", "f1_w", "balanced_accuracy", "roc_auc"]}})
    save("TableS1_split_ratios", "Table S1. Training:test ratios 70:30, 80:20 (main) and 90:10 (mean ± SD, 30 runs "
         "each).", pd.DataFrame(rows), f"70:30 was the best ratio for the RF of Ong et al. {cite['Ong']}; 80:20 for "
                                       f"their ANN.")
    SE = S["sens"]
    rows = []
    for m in CONFIG["models"]:
        a, b = main[main.model == m].set_index("seed"), SE[SE.model == m].set_index("seed")
        rows.append({"Model": m, "Accuracy (screened)": mean_sd(a.accuracy), "Accuracy (SEM items)": mean_sd(b.accuracy),
                     "F1 w (screened)": mean_sd(a.f1_w), "F1 w (SEM items)": mean_sd(b.f1_w),
                     "Mean diff. F1 w (SEM − screened)": mean_sd(b.f1_w - a.f1_w)})
    save("TableS2_sensitivity_SEM_items", "Table S2. Sensitivity run: SEM-retained items without correlation "
         "screening (mean ± SD, same 30 splits).", pd.DataFrame(rows),
         f"Items: those retained in the SEM of Benito et al. {cite['Benito']} after code mapping (DA1–DA4, EA1–EA5, "
         "TA1–TA7, CA1–CA6, BI1–BI4, BI6); GOA was not in that model, so GOA1–GOA5 were all used.")
    PW = S["pairwise"].copy()
    PW["Metric"] = PW["Metric"].map(METRIC_LABELS)
    PW["Mean difference"] = PW["Mean difference"].map(f3)
    PW["SD"] = PW["SD"].map(f3)
    PW["Corrected t (df = 29)"] = PW["Corrected t (df = 29)"].map(f3)
    PW["p"] = PW["p"].map(lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}")
    save("TableS3_pairwise", "Table S3. Paired differences between models over the same 30 splits (mean ± SD) and "
         "corrected resampled t-test.", PW,
         f"Corrected resampled t-test {cite['Nadeau']}; p-values are not adjusted for multiple comparisons.")
    MJ = pd.DataFrame(S["majority"]["per_run"])
    for m in CONFIG["models"]:
        MJ[f"Accuracy {m}"] = main[main.model == m].sort_values("seed").accuracy.values
    MJ["majority_rate"] = MJ["majority_rate"].map(lambda v: f"{v:.3f}")
    for m in CONFIG["models"]:
        MJ[f"Accuracy {m}"] = MJ[f"Accuracy {m}"].map(lambda v: f"{v:.3f}")
    save("TableS4_majority_rate_per_run", "Table S4. Majority-class rate and test accuracy for each of the 30 test "
         "sets (80:20).", MJ.rename(columns={"seed": "Seed", "n_test": "n test", "majority_rate": "Majority rate"}))
    FB = S["fallbacks"]
    fb_main = FB[(FB.kind == "main")]
    fbt = (fb_main.assign(level=np.where(fb_main.fold == "outer", "outer", "inner"))
           .groupby(["construct", "level"]).size().unstack(fill_value=0).reindex(CONFIG["predictors"], fill_value=0))
    fbt = fbt.reindex(columns=["outer", "inner"], fill_value=0).reset_index()
    fbt.columns = ["Construct", "Outer training sets (of 30)", "Inner CV folds (of 150)"]
    save("TableS5_screening_fallbacks", "Table S5. How often screening kept no item of a construct and the item with "
         "the highest r was kept instead (80:20 runs).", fbt,
         "Per-run and per-fold detail, including the 70:30, 90:10 and single-factor runs: "
         "logs/screening_fallbacks.csv.")
    FB.to_csv(out / "logs" / "screening_fallbacks.csv", index=False)
    (tabdir / "tables.md").write_text("# Tables (captions above the tables, LNCS style)\n\n" + "\n".join(md_parts),
                                      encoding="utf-8")
    write_numbers(out, S)
    log("wrote tables.md and numbers.json")


def write_numbers(out: Path, S: dict):
    sh = {m: {"mean_abs": {k: float(v) for k, v in S["shap"][m]["mean_abs"].items()},
              "rank": {k: int(v) for k, v in S["shap"][m]["rank"].items()}, "output": S["shap"][m]["output"]}
          for m in CONFIG["models"]}
    N = {"versions": versions(), "perf": S["perf"], "majority": S["majority"], "best": S["best"],
         "sd_checks": S["sd_checks"], "pairwise": S["pairwise"].to_dict("records"),
         "hyperparameters": S["hyper"].to_dict("records"), "shap": sh,
         "single_factor": S["single"].reset_index().to_dict("records"), "spearman": S["spearman"],
         "kept_pct": S["kept_pct"], "confusion": S["confusion"].tolist(),
         "ann_epochs": {"median": float(np.median(S["ann_epochs"])), "min": int(min(S["ann_epochs"])),
                        "max": int(max(S["ann_epochs"]))},
         "n_convergence_warnings": {m: S["perf"][m]["n_conv"] for m in CONFIG["models"]},
         "ratios": {f"{round(100 * (1 - ts))}:{round(100 * ts)}|{m}": {k: float(S['ratios'][(S['ratios'].test_size == ts) & (S['ratios'].model == m)][k].mean())
                                                                       for k in ["accuracy", "f1_w", "balanced_accuracy", "roc_auc"]}
                    for ts in sorted(S["ratios"].test_size.unique()) for m in CONFIG["models"]}}
    (out / "tables" / "numbers.json").write_text(json.dumps(N, indent=1, default=jsonable), encoding="utf-8")


def md(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "/").replace("\n", "\\n")
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


# =============================================================================================================
# Stage: figures
# =============================================================================================================
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": CONFIG["font_pt"], "axes.titlesize": CONFIG["font_pt"],
                         "axes.labelsize": CONFIG["font_pt"], "xtick.labelsize": CONFIG["font_pt"],
                         "ytick.labelsize": CONFIG["font_pt"], "legend.fontsize": CONFIG["font_pt"],
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": CONFIG["figure_dpi"]})
    return plt


CM = 1 / 2.54


def stage_figures(out: Path, S: dict | None = None):
    import joblib
    plt = setup_matplotlib()
    log = Log(out / "logs" / "figures.log").start()
    S = S or summarize(out)
    ill = joblib.load(out / "cache" / "illustrative.joblib")
    figdir = out / "figures"
    W = CONFIG["figure_width_cm"] * CM
    P, mj, best = S["perf"], S["majority"]["mean"], S["best"]["best"]
    cite = CONFIG["cite"]
    caps = []

    def save(fig, name, caption):
        fig.savefig(figdir / f"{name}.png", dpi=CONFIG["figure_dpi"], bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        caps.append(f"{caption}\n")
        log(f"wrote {name}.png")

    # ---- Fig. 2: accuracy and weighted F1 (dot-and-whisker; a bar chart would need a zero baseline)
    fig, ax = plt.subplots(figsize=(W, 5.2 * CM))
    xs = np.arange(len(CONFIG["models"]))
    for j, (k, mk, lab) in enumerate([("accuracy", "o", "Accuracy"), ("f1_w", "s", "Weighted F1")]):
        for i, m in enumerate(CONFIG["models"]):
            ax.errorbar(xs[i] + (j - 0.5) * 0.22, P[m][k]["mean"], yerr=P[m][k]["sd"], fmt=mk, ms=5, capsize=3,
                        color=MODEL_COLORS[m], mfc=MODEL_COLORS[m] if j == 0 else "white", lw=1,
                        label=lab if i == 0 else None)
    ax.axhline(mj, ls="--", color=OKABE_ITO["black"], lw=0.9)
    ax.text(xs[-1] + 0.45, mj, f"Majority-class rate {mj:.3f}", va="bottom", ha="right", fontsize=CONFIG["font_pt"])
    ax.set_xticks(xs, CONFIG["models"])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_ylabel("Mean test score (±1 SD)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="0.2", label="Accuracy"),
                       Line2D([], [], marker="s", ls="none", color="0.2", mfc="white", label="Weighted F1")],
              loc="lower left", frameon=False, ncol=2)
    save(fig, "Fig2_performance",
         f"Fig. 2. Mean test accuracy (filled circles) and weighted F1 (open squares) of RF {cite['RF']}, SVM "
         f"{cite['SVM']} and ANN {cite['ANN']} over the 30 test sets (80:20); error bars: ±1 SD; dashed line: mean "
         f"majority-class rate ({mj:.3f}).")
    # ---- Fig. 3: confusion matrix of the best model
    cm = S["confusion"]
    rowpct = 100 * cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.0 * CM, 6.4 * CM))
    im = ax.imshow(rowpct, cmap="viridis", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({rowpct[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if rowpct[i, j] < 60 else "black", fontsize=CONFIG["font_pt"])
    names = [CONFIG["class_names"][0], CONFIG["class_names"][1]]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Observed class")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row %")
    save(fig, "Fig3_confusion_matrix",
         f"Fig. 3. Confusion matrix of the best model ({best}), summed over the 30 test sets: counts and row "
         f"percentages (share of each observed class).")
    # ---- Fig. 4 (depth 3) and Fig. S1 (depth 4): one tree of the illustrative RF
    rf = ill["RF"]["model"].named_steps["clf"]
    tree = rf.estimators_[0]
    crit = rf.criterion
    n_est = rf.n_estimators
    nsm = ill["RF"]["n_after_smote"]
    for depth, name, width_cm in [(CONFIG["tree_depth_main"], "Fig4_rf_tree", CONFIG["figure_width_cm"]),
                                  (CONFIG["tree_depth_supplement"], "FigS1_rf_tree_depth4", 19.0)]:
        fig = draw_tree(plt, tree, CONFIG["predictors"], depth, width_cm, crit)
        stag = (" To keep 8-pt labels legible, every second box of the " +
                " and ".join(f"level-{r}" for r in fig.staggered_rows) + " row is drawn lower."
                if fig.staggered_rows else "")
        cap = (f"One tree (the first of {n_est}) of the illustrative RF {cite['RF']}, refitted on all 254 respondents "
               f"with its most frequent configuration ({ill['RF']['freq']} of 30 runs; {crit} criterion) and the items "
               f"kept in at least 15 of the 30 training sets; for illustration only, not used for any metric. "
               f"Shown to depth {depth} (cf. Ong et al. {cite['Ong']}, Fig. 3). Nodes: split rule on the 1–5 construct "
               f"scale (left branch: true), {crit}, samples (bootstrap draws from the {nsm} training rows after SMOTE, "
               f"so the counts include synthetic rows), value [Not high, High] and majority class; the labels are "
               f"written out in the top node. Color: majority class and its share." + stag)
        save(fig, name, ("Fig. 4. " if depth == CONFIG["tree_depth_main"] else "Fig. S1. ") + cap)
    # ---- Fig. 5: ANN architecture
    acfg = ill["ANN"]["config"]
    fig = draw_ann(plt, CONFIG["predictors"], tuple(acfg["hidden_layer_sizes"]), acfg["activation"])
    act = {"logistic": "sigmoid (logistic)", "relu": "ReLU", "tanh": "tanh"}[acfg["activation"]]
    hl = tuple(acfg["hidden_layer_sizes"])
    hidden_txt = (f"one hidden layer of {hl[0]} neurons" if len(hl) == 1 else
                  f"two hidden layers of {hl[0]} and {hl[1]} neurons")
    save(fig, "Fig5_ann_architecture",
         f"Fig. 5. Architecture of the illustrative ANN {cite['ANN']} (cf. Ong et al. {cite['Ong']}, Fig. 4), the "
         f"most frequent complete configuration ({ill['ANN']['freq']} of 30 runs): inputs GOA, DA, EA, TA, CA and BI; "
         f"{hidden_txt} with {act} activation; one logistic output unit giving P(High). Adam, alpha = "
         f"{acfg['alpha']}, initial learning rate = {acfg['learning_rate_init']}.")
    # ---- Fig. 6: training and validation loss
    a = ill["ANN"]
    ep = np.arange(1, len(a["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(W, 5.2 * CM))
    ax.plot(ep, a["train_loss"], "o", ms=2, color=OKABE_ITO["blue"], label="Training loss")
    ax.plot(ep, a["val_loss"], "-", lw=1.2, color=OKABE_ITO["vermillion"], label="Validation loss")
    ax.axvline(a["best_epoch"], ls=":", color=OKABE_ITO["grey"], lw=1)
    right = a["best_epoch"] > 0.6 * len(ep)
    ax.text(a["best_epoch"] + (-2 if right else 2), ax.get_ylim()[1], f"lowest validation loss (epoch {a['best_epoch']})",
            va="top", ha="right" if right else "left", fontsize=CONFIG["font_pt"])
    ax.set_xlim(0, len(ep) + 2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-loss")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.97, 0.66))
    save(fig, "Fig6_ann_loss",
         f"Fig. 6. Training loss (dots) and validation loss (line) of the illustrative ANN against epochs (cf. Ong et "
         f"al. {cite['Ong']}, Fig. 5): Adam, {CONFIG['loss_curve_epochs']} epochs with partial_fit, group-aware 90:10 "
         f"training/validation split of all respondents ({a['n_train']}/{a['n_val']} rows), SMOTE on the 90% only "
         f"({a['n_train_after_smote']} rows); dotted line: lowest validation loss (epoch {a['best_epoch']}"
         + (", the last epoch: validation loss was still decreasing" if a["best_epoch"] == len(ep) else "")
         + "). For illustration only.")
    # ---- Fig. 7: SHAP beeswarm of the best model
    sh = S["shap"][best]
    fig = draw_beeswarm(plt, sh["values"], sh["X"], sh["features"], sh["output"])
    n_rows = sh["values"].shape[0]
    save(fig, "Fig7_shap_beeswarm",
         f"Fig. 7. SHAP values {cite['SHAP']} of the best model ({best}) for the {n_rows:,} pooled test rows of the 30 "
         f"runs, computed on the construct scores; constructs ordered by mean |SHAP|. Each dot is one test "
         f"respondent in one run; color: construct score (1–5); x: contribution to the predicted {sh['output']}.")
    # ---- Fig. 8: single-factor ranking
    sf = S["single"].sort_values("acc", ascending=True)
    fig, ax = plt.subplots(figsize=(W, 5.6 * CM))
    yy = np.arange(len(sf))
    ax.errorbar(sf["acc"], yy + 0.12, xerr=sf["acc_sd"], fmt="o", ms=5, capsize=3, color=OKABE_ITO["blue"],
                label="Accuracy")
    ax.errorbar(sf["bal"], yy - 0.12, xerr=sf["bal_sd"], fmt="s", ms=4.5, capsize=3, color=OKABE_ITO["vermillion"],
                mfc="white", label="Balanced accuracy")
    ax.axvline(mj, ls="--", color=OKABE_ITO["black"], lw=0.9, label=f"Majority-class rate ({mj:.3f})")
    ax.set_yticks(yy, sf.index)
    ax.set_xlabel("Mean test score of an ANN trained on one construct (±1 SD)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=CONFIG["font_pt"],
              handletextpad=0.4, columnspacing=1.2)
    save(fig, "Fig8_single_factor",
         f"Fig. 8. Single-factor ranking (Ong et al. {cite['Ong']}): mean test accuracy (circles) and balanced "
         f"accuracy (squares) ±1 SD of an ANN trained on each construct alone, over the same 30 splits; ranked by "
         f"accuracy, highest at the top; dashed line: mean majority-class rate.")
    (figdir / "captions.md").write_text("# Figure captions (LNCS style; Fig. 1 is the framework in the Introduction)\n\n"
                                        + "\n".join(caps), encoding="utf-8")
    (out / "captions.md").write_text((figdir / "captions.md").read_text(encoding="utf-8"), encoding="utf-8")


TREE_FONT = ["Arial Narrow", "Liberation Sans Narrow", "DejaVu Sans"]     # narrow sans-serif keeps 8 pt legible


def draw_tree(plt, tree, features, depth, width_cm, criterion):
    """Rounded, filled boxes; labels written out in the top node only, numbers in the others. If boxes of one row
    would overlap at 8 pt, every second box of that row is moved down (staggered); nothing is shrunk."""
    from matplotlib.colors import to_rgb
    t = tree.tree_
    pos, leaves = {}, []

    def walk(n, d):
        if t.children_left[n] == -1 or d == depth:
            leaves.append(n)
            pos[n] = (len(leaves) - 1, d)
            return pos[n][0]
        xl = walk(t.children_left[n], d + 1)
        xr = walk(t.children_right[n], d + 1)
        pos[n] = ((xl + xr) / 2, d)
        return pos[n][0]
    walk(0, 0)
    nl = len(leaves)
    cn, ch = to_rgb(OKABE_ITO["orange"]), to_rgb(OKABE_ITO["skyblue"])
    labels, colors = {}, {}
    for n, (x, d) in pos.items():
        w = t.weighted_n_node_samples[n]
        frac = t.value[n][0] / t.value[n][0].sum()
        counts = np.rint(frac * w).astype(int)
        cls = int(np.argmax(frac))
        strength = (frac.max() - 0.5) / 0.5
        colors[n] = tuple(1 - (1 - c) * (0.15 + 0.85 * strength) for c in (ch if cls == 1 else cn))
        is_leaf = t.children_left[n] == -1
        rule = "" if is_leaf else f"{features[t.feature[n]]} ≤ {t.threshold[n]:.2f}"
        cname = CONFIG["class_names"][cls]
        if n == 0:
            lines = [rule, f"{criterion} = {t.impurity[n]:.2f}", f"samples = {int(round(w))}",
                     f"value = [{counts[0]}, {counts[1]}]", f"class = {cname}"]
        else:
            lines = ([rule] if rule else []) + [f"{t.impurity[n]:.2f}", f"{int(round(w))}",
                                                f"[{counts[0]}, {counts[1]}]", cname]
        if d == depth and not is_leaf:
            lines.append("(…)")
        labels[n] = "\n".join(lines)
    level_cm, drop = 2.35, 1.0                       # vertical distance between levels; stagger offset (levels)
    rows = {}
    for n, (x, d) in pos.items():
        rows.setdefault(d, []).append(n)
    stagger_rows = set()
    for attempt in range(depth + 2):
        yof = {n: pos[n][1] + sum(drop for r in stagger_rows if r < pos[n][1]) +
               (drop if pos[n][1] in stagger_rows and sorted(rows[pos[n][1]], key=lambda m: pos[m][0]).index(n) % 2 else 0)
               for n in pos}
        ymax = max(yof.values())
        fig, ax = plt.subplots(figsize=(width_cm * CM, (ymax + 1.15) * level_cm * CM))
        ax.set_xlim(-0.5, nl - 0.5)
        ax.set_ylim(ymax + 0.62, -0.62)
        ax.axis("off")
        txt = {n: ax.text(pos[n][0], yof[n], labels[n], ha="center", va="center", fontsize=CONFIG["font_pt"],
                          family=TREE_FONT, linespacing=1.05, zorder=3,
                          bbox=dict(boxstyle="round,pad=0.22", fc=colors[n], ec="0.35", lw=0.6)) for n in pos}
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        ext = {n: txt[n].get_bbox_patch().get_window_extent(rend) for n in pos}
        clash = {pos[a][1] for a in pos for b in pos if a < b and ext[a].overlaps(ext[b])
                 and pos[a][1] == pos[b][1]}
        clash -= stagger_rows
        if not clash:
            break
        stagger_rows |= {min(clash)}
        plt.close(fig)
    for n, (x, d) in pos.items():
        if t.children_left[n] != -1 and d < depth:
            for k, child in enumerate([t.children_left[n], t.children_right[n]]):
                ax.plot([x, pos[child][0]], [yof[n], yof[child]], color="0.4", lw=0.6, zorder=1)
                if n == 0:
                    bot = ax.transData.inverted().transform((0, ext[0].y0))[1]
                    ax.text(x + (pos[child][0] - x) * 0.32, bot + 0.16, ["True", "False"][k], ha="center",
                            va="center", fontsize=CONFIG["font_pt"], family=TREE_FONT, color="0.2",
                            bbox=dict(fc="white", ec="none", pad=0.4), zorder=2)
    fig.staggered_rows = sorted(stagger_rows)
    return fig


def draw_ann(plt, inputs, hidden, activation):
    fig, ax = plt.subplots(figsize=(CONFIG["figure_width_cm"] * CM, 6.4 * CM))
    ax.axis("off")
    layers = [len(inputs)] + list(hidden) + [1]
    xs = np.linspace(0, 1, len(layers))
    coords = []
    step = 0.9 / (max(layers) - 1)
    for x, n in zip(xs, layers):
        ys = 0.5 - step * (np.arange(n) - (n - 1) / 2)          # centered, top to bottom
        coords.append([(x, yv) for yv in ys])
    for a, b in zip(coords[:-1], coords[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                ax.plot([x0, x1], [y0, y1], color="0.75", lw=0.4, zorder=1)
    act = {"logistic": "sigmoid", "relu": "ReLU", "tanh": "tanh"}[activation]
    for L, pts in enumerate(coords):
        col = OKABE_ITO["skyblue"] if L == 0 else (OKABE_ITO["orange"] if L == len(coords) - 1 else OKABE_ITO["green"])
        for i, (x, yv) in enumerate(pts):
            ax.scatter([x], [yv], s=70, color=col, edgecolor="0.2", lw=0.6, zorder=3)
            if L == 0:
                ax.text(x - 0.035, yv, inputs[i], ha="right", va="center")
        if L == len(coords) - 1:
            ax.text(pts[0][0] + 0.035, pts[0][1], "P(High)\n(PE class)", ha="left", va="center")
    ax.text(xs[0], -0.06, "Input layer\n(6 construct scores)", ha="center", va="top")
    for L in range(1, len(coords) - 1):
        ax.text(xs[L], -0.06, f"Hidden layer {L}\n({layers[L]} neurons, {act})", ha="center", va="top")
    ax.text(xs[-1], -0.06, "Output layer\n(1 unit, logistic)", ha="center", va="top")
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.2, 1.0)
    return fig


def draw_beeswarm(plt, sv, Xv, features, output_label):
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)               # least important at the bottom
    fig, ax = plt.subplots(figsize=(CONFIG["figure_width_cm"] * CM, 6.6 * CM))
    rng = np.random.default_rng(0)
    for row, j in enumerate(order):
        v = sv[:, j]
        bins = np.round(v / (np.ptp(sv) / 120 + 1e-12))
        jitter = np.zeros(len(v))
        for b in np.unique(bins):
            idx = np.where(bins == b)[0]
            k = len(idx)
            jitter[idx] = (rng.permutation(k) - (k - 1) / 2) / max(k, 1) * min(0.8, 0.02 * k)
        sc = ax.scatter(v, row + jitter, c=Xv[:, j], cmap="viridis", vmin=1, vmax=5, s=3, lw=0, rasterized=True)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks(range(len(order)), [features[j] for j in order])
    ax.set_xlabel(f"SHAP value (contribution to the predicted {output_label})")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, aspect=30)
    cb.set_label("Construct score (1–5)")
    return fig


# =============================================================================================================
# Stage: check (Step 0)
# =============================================================================================================
def stage_check(out: Path):
    log = Log(out / "logs" / "step0_check.log").start()
    log("CONFIG\n" + config_text())
    log("VERSIONS", json.dumps(versions()))
    raw, raw_headers = read_raw(CONFIG["data_file"])
    rev = reverse_code(raw)
    Q = parse_questionnaire(CONFIG["questionnaire_file"])
    sem_items, sem_data = read_sem(CONFIG["sem_file"])
    report = {}
    # (a) headers
    log("\n(a) HEADERS")
    cols = [str(c).strip() for c in raw_headers]
    p0, p1 = CONFIG["ta_positions_1based"]
    cols[p0 - 1:p1] = [f"TA{i}" for i in range(1, 8)]
    a = pd.DataFrame({"Position": range(1, 42), "Raw header": [repr(h) for h in raw_headers], "Renamed": cols})
    log(a.to_string(index=False))
    per = []
    for code, (name, items) in CONFIG["constructs"].items():
        found = [c for c in cols if re.match(rf"{code}\d+$", c)]
        per.append({"Construct": code, "Name": name, "CONFIG items": ", ".join(items), "Items in file": ", ".join(found),
                    "Match": found == items})
    per = pd.DataFrame(per)
    log(per.to_string(index=False))
    assert per["Match"].all()
    report["a"] = {"headers": a, "per_construct": per}
    # (b) coding direction and PE classes
    log("\n(b) CODING DIRECTION")
    Q["First option"] = Q["Options"].map(lambda o: o[0] if o else "")
    Q["Last option"] = Q["Options"].map(lambda o: o[-1] if o else "")
    Q["n options"] = Q["Options"].map(len)
    Q["Agreement scale"] = Q["Options"].map(lambda o: o == LIKERT_AGREE)
    log(Q[["Item", "n options", "First option", "Last option", "Agreement scale"]].to_string(index=False))
    log("Items without the 5-option agreement scale:", ", ".join(Q.loc[~Q["Agreement scale"], "Item"]))
    agree_items = Q.loc[Q["Agreement scale"], "Item"]
    log(f"Raw means of the {len(agree_items)} agreement items: {raw.mean()[agree_items].min():.2f}-"
        f"{raw.mean()[agree_items].max():.2f} (1 = Strongly agree in the questionnaire)")
    assert len(sem_data) == len(raw), f"SEM indicator data has {len(sem_data)} rows"
    cmp_ = pd.DataFrame([{"Item": i, "= raw x": float((sem_data[i].values == raw[i].values).mean()),
                          "= 6 - x": float((sem_data[i].values == rev[i].values).mean())} for i in sem_data.columns])
    log(f"SmartPLS indicator data ({len(sem_data)} rows x {sem_data.shape[1]} items) vs Book2.xlsx, share of rows "
        f"equal: to raw x {cmp_['= raw x'].min():.3f}-{cmp_['= raw x'].max():.3f}; "
        f"to 6 - x {cmp_['= 6 - x'].min():.3f}-{cmp_['= 6 - x'].max():.3f}")
    cls_rows = []
    for label, items in [("PE3-PE7 (CONFIG)", CONFIG["target_items"]), ("PE1-PE7", CONFIG["constructs"]["PE"][1])]:
        s = pe_score(rev, items)
        y = pe_class(s)
        cls_rows.append({"Target": label, "High (>= 4.0)": int(y.sum()), "Not high": int((1 - y).sum()),
                         "% High": round(100 * y.mean(), 1), "Score exactly 4.0": int((s.round(6) == 4).sum()),
                         "Mean score": round(s.mean(), 3)})
    s_unrev = raw[CONFIG["target_items"]].mean(axis=1)
    y_unrev = pe_class(s_unrev)
    cls_rows.append({"Target": "PE3-PE7, NOT reversed (for contrast)", "High (>= 4.0)": int(y_unrev.sum()),
                     "Not high": int((1 - y_unrev).sum()), "% High": round(100 * y_unrev.mean(), 1),
                     "Score exactly 4.0": int((s_unrev.round(6) == 4).sum()), "Mean score": round(s_unrev.mean(), 3)})
    cls_ = pd.DataFrame(cls_rows)
    log(cls_.to_string(index=False))
    y = pe_class(pe_score(rev))
    assert {1: int(y.sum()), 0: int((1 - y).sum())} == CONFIG["expected_class_counts"]
    try:
        reverse_code(rev)
        raise AssertionError("double reverse coding was not caught")
    except RuntimeError:
        log("Double-reversal guard: OK (second call raises)")
    report["b"] = {"questionnaire": Q, "sem_vs_book2": cmp_, "classes": cls_}
    # (c) DA2
    log("\n(c) DA2")
    log("DA2 options:", " | ".join(Q.set_index("Item").loc["DA2", "Options"]))
    log("DA2 raw counts:", raw["DA2"].value_counts().sort_index().to_dict())
    ns = raw.index[raw["DA2"] == 5]
    da2 = pd.DataFrame({"Excel row": ns + 2, "DA1": raw.loc[ns, "DA1"], "DA2 raw": raw.loc[ns, "DA2"],
                        "DA2 reversed": rev.loc[ns, "DA2"], "DA3": raw.loc[ns, "DA3"], "DA4": raw.loc[ns, "DA4"],
                        "SEM DW2'": sem_data.loc[ns, "DA2"].values, "PE class": y.loc[ns].map(CONFIG["class_names"])})
    log(da2.to_string(index=False))
    keep = raw["DA2"] != 5
    log(f"DA2-PE score r: all 254 = {np.corrcoef(rev['DA2'], pe_score(rev))[0, 1]:.3f}; without the 'Not sure' "
        f"answers (n = {keep.sum()}) = {np.corrcoef(rev.loc[keep, 'DA2'], pe_score(rev)[keep])[0, 1]:.3f}")
    report["c"] = da2
    # (d) duplicate groups
    log("\n(d) DUPLICATE GROUPS")
    g = response_groups(raw)
    sizes = g.value_counts()
    d_rows = []
    for gid in sizes[sizes > 1].index:
        idx = g.index[g == gid]
        pattern = raw.loc[idx[0]]
        d_rows.append({"Group": int(gid), "Size": len(idx), "Excel rows": ", ".join(str(i + 2) for i in idx),
                       "Answers": "all " + str(pattern.iloc[0]) if pattern.nunique() == 1 else
                       f"{pattern.nunique()} distinct values", "PE class": CONFIG["class_names"][int(y.loc[idx[0]])],
                       "Class pure": bool(y.loc[idx].nunique() == 1)})
    d_ = pd.DataFrame(d_rows).sort_values("Size", ascending=False)
    n_pat, n_dup_rows = g.nunique(), int(sizes[sizes > 1].sum())
    log(f"Distinct patterns: {n_pat}; rows in duplicate groups: {n_dup_rows}; duplicate groups: {(sizes > 1).sum()}")
    log(d_.to_string(index=False))
    assert n_pat == CONFIG["expected_distinct_patterns"] and n_dup_rows == CONFIG["expected_rows_in_duplicate_groups"]
    report["d"] = d_
    # (e) SEM-retained items
    log("\n(e) SEM-RETAINED ITEMS (outer loadings, codes mapped)")
    e_rows = []
    for code, (name, items) in CONFIG["constructs"].items():
        kept = sem_items.loc[sem_items["New code"].str.match(rf"{code}\d+$"), "New code"].tolist()
        sem_c = sem_items.loc[sem_items["New code"].isin(kept), "SEM construct"].unique().tolist()
        e_rows.append({"Construct": code, "SEM name": ", ".join(sem_c) or "(not in the SEM model)",
                       "Retained": ", ".join(kept) or "-", "Not retained": ", ".join(i for i in items if i not in kept)})
    e_ = pd.DataFrame(e_rows)
    log(e_.to_string(index=False))
    report["e"] = {"by_construct": e_, "items": sem_items}
    lines = ["# Step 0 data checks\n", "## (a) Headers\n", md(a), "", md(per),
             "\n## (b) Coding direction and PE classes\n",
             md(Q[["Item", "n options", "First option", "Last option", "Agreement scale"]]), "", md(cmp_), "",
             md(cls_), "\n## (c) DA2\n", md(da2), "\n## (d) Duplicate groups\n", md(d_),
             "\n## (e) SEM-retained items\n", md(e_)]
    (out / "logs" / "step0_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


# =============================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["check", "run", "figures", "tables", "all"], default="check")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs"))
    ap.add_argument("--selftest", action="store_true", help="run the leakage and reproducibility self-tests")
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ["logs", "tables", "figures", "cache"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    print("CONFIG\n" + config_text(), flush=True)
    if args.selftest:
        selftest(out)
        return
    if args.stage in ("check", "all"):
        stage_check(out)
    if args.stage in ("run", "all"):
        stage_run(out)
    S = summarize(out) if args.stage in ("tables", "figures", "all") else None
    if args.stage in ("tables", "all"):
        stage_tables(out, S)
    if args.stage in ("figures", "all"):
        stage_figures(out, S)


if __name__ == "__main__":
    main()
