"""
Determinants of self-rated health and happiness
================================================

Reproduces the two models of the project end to end:

1. Binary logit:   P(poor self-rated health) ~ BMI class + age + smoking
                   + GP visit + nervousness
2. Ordered logit:  happiness (4 ordered levels) ~ poor health + age
                   + nervousness + discouragement

Usage
-----
    python src/analysis.py                       # expects data/raw/2010_base1.dta
    python src/analysis.py --data path/to/file.dta

Outputs (written to results/)
-----------------------------
    tables/descriptives.csv        sample description
    tables/logit_health.csv        coefficients, odds ratios, marginal effects
    tables/ologit_happiness.csv    coefficients and odds ratios
    tables/model_fit.csv           AUC, accuracy, pseudo R2, N
    figures/health_by_bmi.png      share in poor health by BMI class
    figures/roc_curve.png          ROC curve of the logit model
    figures/odds_ratios.png        odds ratios of both models
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

BMI_LABELS = {1: "Underweight (<18.5)", 2: "Normal (18.5-25)", 3: "Overweight (25-30)", 4: "Obese (30+)"}


# ---------------------------------------------------------------------------
# 1. Data preparation
# ---------------------------------------------------------------------------
def load_and_prepare(path: Path) -> pd.DataFrame:
    """Load the raw survey extract and build the analysis variables.

    Sample restrictions (2,667 -> 2,594 respondents):
      * drop the 69 respondents with missing BMI;
      * drop the 4 respondents whose marital status is "spouse in an
        institution" or "refused" (too few to be analysed).
    Income (revucinsee) is not used: more than 5% of values are missing.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnicodeWarning)  # Latin-1 labels in the source file
        raw = pd.read_stata(path, convert_categoricals=False)
    num = lambda s: pd.to_numeric(s, errors="coerce")  # some columns are stored as text

    df = raw.copy()
    for col in ["etatleg", "etasante", "nerveu", "decourag", "heureux", "fume", "vugene"]:
        df[col] = num(df[col])

    df = df[df["imc"].notna() & ~df["etatleg"].isin([6, 7])].copy()

    # Outcome of model 1: poor self-rated health
    # etasante: 1 very good, 2 good, 3 fair, 4 poor, 5 very poor
    df["poor_health"] = (df["etasante"] >= 3).astype(int)

    # BMI in WHO classes (1 underweight ... 4 obese)
    df["bmi_class"] = pd.cut(df["imc"], [0, 18.5, 25, 30, np.inf], right=False, labels=[1, 2, 3, 4]).astype(int)

    # Smoking: 1 daily, 2 occasionally, 3 never (higher = smokes less)
    df["smoking"] = df["fume"]

    # Saw a GP in the last 12 months: 1 yes, 2 no
    df["no_gp_visit"] = (df["vugene"] == 2).astype(int)

    # Nervousness over the last 4 weeks. Original scale 1 (all the time) to
    # 5 (never). The two smallest categories are merged, giving 4 levels:
    # 1 often, 2 sometimes, 3 rarely, 4 never (higher = less nervous)
    df["calm"] = df["nerveu"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4})

    # Discouragement, same recoding: 1 often ... 4 never (higher = less discouraged)
    df["not_discouraged"] = df["decourag"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4})

    # Outcome of model 2: happiness. Original 1 (all the time) to 5 (never);
    # "rarely" and "never" are merged: 1 all the time, 2 most of the time,
    # 3 sometimes, 4 rarely or never (higher = less happy)
    df["unhappiness"] = df["heureux"].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 4})

    return df


# ---------------------------------------------------------------------------
# 2. Descriptive statistics
# ---------------------------------------------------------------------------
def describe(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("Respondents", len(df)),
        ("Median age", df["age"].median()),
        ("Share in poor health (fair, poor, very poor)", df["poor_health"].mean()),
        ("Share who did not see a GP in 12 months", df["no_gp_visit"].mean()),
        ("Share of non-smokers", (df["smoking"] == 3).mean()),
        ("Share never discouraged", (df["not_discouraged"] == 4).mean()),
    ]
    out = pd.DataFrame(rows, columns=["statistic", "value"])
    out["value"] = out["value"].round(3)
    return out


def chi2_test(df: pd.DataFrame, a: str, b: str) -> tuple[float, float]:
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(df[a], df[b]))
    return chi2, p


# ---------------------------------------------------------------------------
# 3. Model 1: binary logit on poor self-rated health
# ---------------------------------------------------------------------------
def health_logit(df: pd.DataFrame):
    model = smf.logit("poor_health ~ bmi_class + age + smoking + no_gp_visit + calm", data=df).fit(disp=0)
    me = model.get_margeff(at="overall").summary_frame()
    table = pd.DataFrame(
        {
            "coef": model.params,
            "std_err": model.bse,
            "p_value": model.pvalues,
            "odds_ratio": np.exp(model.params),
        }
    )
    table["marginal_effect"] = me["dy/dx"]
    return model, table.round(4)


# ---------------------------------------------------------------------------
# 4. Model 2: ordered logit on happiness
# ---------------------------------------------------------------------------
def happiness_ologit(df: pd.DataFrame, regressors: list[str]):
    model = OrderedModel(df["unhappiness"], df[regressors], distr="logit").fit(method="bfgs", maxiter=2000, disp=0)
    k = len(regressors)
    table = pd.DataFrame(
        {
            "coef": model.params[:k],
            "std_err": model.bse[:k],
            "p_value": model.pvalues[:k],
            "odds_ratio": np.exp(model.params[:k]),
        }
    )
    return model, table.round(4)


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def plot_health_by_bmi(df: pd.DataFrame, path: Path) -> None:
    share = df.groupby("bmi_class")["poor_health"].mean().rename(index=BMI_LABELS) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(share.index, share.values, color="#2b6cb0")
    for i, v in enumerate(share.values):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center")
    ax.set_ylabel("% reporting fair or poor health")
    ax.set_title("Self-rated health by BMI class")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y: pd.Series, p: pd.Series, auc: float, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#2b6cb0", lw=2, label=f"Logit model (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve, poor self-rated health")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_odds_ratios(t1: pd.DataFrame, t2: pd.DataFrame, path: Path) -> None:
    labels1 = {
        "bmi_class": "BMI class (+1)",
        "age": "Age (+1 year)",
        "smoking": "Smokes less (+1 level)",
        "no_gp_visit": "No GP visit in 12 months",
        "calm": "Less nervous (+1 level)",
    }
    labels2 = {
        "poor_health": "Poor self-rated health",
        "age": "Age (+1 year)",
        "calm": "Less nervous (+1 level)",
        "not_discouraged": "Less discouraged (+1 level)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t, lab, title in [
        (axes[0], t1.drop(index="Intercept"), labels1, "Model 1: odds of poor health"),
        (axes[1], t2, labels2, "Model 2: odds of being less happy"),
    ]:
        names = [lab[i] for i in t.index]
        ax.barh(names, t["odds_ratio"] - 1, left=1, color=np.where(t["odds_ratio"] > 1, "#c53030", "#2f855a"))
        ax.axvline(1, color="black", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Odds ratio (1 = no effect)")
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "2010_base1.dta")
    args = parser.parse_args()

    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(args.data)
    describe(df).to_csv(RESULTS / "tables" / "descriptives.csv", index=False)

    chi_bmi, p_bmi = chi2_test(df, "poor_health", "bmi_class")
    chi_hap, p_hap = chi2_test(df, "unhappiness", "poor_health")

    m1, t1 = health_logit(df)
    p_hat = m1.predict(df)
    auc = roc_auc_score(df["poor_health"], p_hat)
    accuracy = ((p_hat >= 0.5).astype(int) == df["poor_health"]).mean()
    t1.to_csv(RESULTS / "tables" / "logit_health.csv")

    # Full specification first: smoking turns out not significant ...
    m2_full, t2_full = happiness_ologit(df, ["poor_health", "age", "smoking", "calm", "not_discouraged"])
    # ... so the retained model drops it
    m2, t2 = happiness_ologit(df, ["poor_health", "age", "calm", "not_discouraged"])
    t2.to_csv(RESULTS / "tables" / "ologit_happiness.csv")

    fit = pd.DataFrame(
        [
            ("Model 1 logit", "N", int(m1.nobs)),
            ("Model 1 logit", "McFadden pseudo R2", round(m1.prsquared, 3)),
            ("Model 1 logit", "AUC", round(auc, 3)),
            ("Model 1 logit", "Correctly classified (cut-off 0.5)", round(accuracy, 3)),
            ("Model 1 logit", "Chi2 poor health x BMI class (p-value)", f"{chi_bmi:.1f} ({p_bmi:.2g})"),
            ("Model 2 ordered logit", "N", int(m2.nobs)),
            ("Model 2 ordered logit", "p-value of smoking in full model", round(t2_full.loc["smoking", "p_value"], 3)),
            ("Model 2 ordered logit", "Chi2 happiness x poor health (p-value)", f"{chi_hap:.1f} ({p_hap:.2g})"),
        ],
        columns=["model", "statistic", "value"],
    )
    fit.to_csv(RESULTS / "tables" / "model_fit.csv", index=False)

    plot_health_by_bmi(df, RESULTS / "figures" / "health_by_bmi.png")
    plot_roc(df["poor_health"], p_hat, auc, RESULTS / "figures" / "roc_curve.png")
    plot_odds_ratios(t1, t2, RESULTS / "figures" / "odds_ratios.png")

    pd.set_option("display.width", 120)
    print(f"Sample: {len(df)} respondents\n")
    print("Model 1: logit, poor self-rated health\n", t1, "\n")
    print("Model 2: ordered logit, happiness (higher = less happy)\n", t2, "\n")
    print(fit.to_string(index=False))


if __name__ == "__main__":
    main()
