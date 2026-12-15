# Determinants of self-rated health and happiness

*Déterminants de l'état de santé perçu et du bonheur*: econometrics of qualitative variables on a French health survey.

**Stack:** Python (pandas, statsmodels, scikit-learn, matplotlib) · Stata
**Methods:** binary logit, ordered logit, odds ratios, marginal effects, ROC / AUC, chi-squared tests

## Questions

1. Which individual factors explain whether people describe their health as poor?
2. What drives happiness, and how much does perceived health matter?

## Data

An extract of a 2010 French health survey: 2,594 respondents after cleaning (from 2,667). The microdata is not redistributed, see [`data/README.md`](data/README.md).

Cleaning steps:
- dropped the 69 respondents with no BMI and 4 respondents in marginal marital-status categories;
- excluded income from the models because more than 5% of values are missing;
- regrouped sparse answer categories (nervousness, discouragement, happiness) and grouped BMI into WHO classes.

## Model 1: logit on poor self-rated health

Outcome: 1 if health is described as fair, poor or very poor (32.5% of the sample).

| Variable | Odds ratio | Average marginal effect | p-value |
|---|---|---|---|
| BMI class (+1 class) | **1.48** | +7.0 pts | < 0.001 |
| Age (+1 year) | 1.05 | +0.9 pts | < 0.001 |
| Smokes less (+1 level) | 0.73 | −5.6 pts | < 0.001 |
| No GP visit in the last 12 months | 0.46 | −13.8 pts | < 0.001 |
| Less nervous (+1 level) | 0.59 | −9.3 pts | < 0.001 |

- **BMI:** moving up one BMI class raises the odds of reporting poor health by 48%.
- **Age and smoking:** each extra year raises the odds by 5%; smoking less lowers them by 27% per level.
- **Nervousness:** being one level less nervous lowers the odds of poor health by 41%. Mental health weighs as much as the physical factors.
- **GP visits:** people who did **not** see a doctor are less likely to report poor health. This is reverse causality: people in poor health go to the doctor, not the other way round.
- **Fit:** AUC = 0.76, 73.7% of respondents correctly classified, McFadden pseudo R² = 0.16.

<p align="center">
  <img src="results/figures/roc_curve.png" width="40%">
  <img src="results/figures/health_by_bmi.png" width="55%">
</p>

The bar chart shows a U-shape: underweight respondents also report poor health more often than those of normal weight. A linear BMI-class term misses this. Dummy variables per class would be the natural next step.

## Model 2: ordered logit on happiness

Outcome: how often the person felt happy over the last 4 weeks, in 4 ordered levels from "all the time" to "rarely or never". An ordered logit respects that order with fewer parameters than a multinomial logit. Smoking was not significant (p = 0.67), so the retained model drops it.

| Variable | Odds ratio of being less happy | p-value |
|---|---|---|
| Poor self-rated health | **1.78** | < 0.001 |
| Age (+1 year) | 1.006 | 0.024 |
| Less nervous (+1 level) | 0.60 | < 0.001 |
| Less discouraged (+1 level) | **0.41** | < 0.001 |

- **Health:** people in poor health have 78% higher odds of being in a less happy category.
- **Discouragement and nervousness:** discouragement has the strongest effect. Each level less discouraged cuts the odds of being less happy by 59%.
- **Age:** the effect is small but significant, about +0.6% per year.

![Odds ratios](results/figures/odds_ratios.png)

## Takeaways

- Self-rated health depends on physical factors (BMI, age, smoking) and, just as much, on mental health (stress).
- Happiness depends first on psychological distress and then on perceived health.
- Public policies on well-being need to act on health behaviours and on psychosocial factors together.

## Run it

```bash
pip install -r requirements.txt
python src/analysis.py          # needs data/raw/2010_base1.dta
```

The script rebuilds every table in `results/tables/` and every figure in `results/figures/`. The same pipeline in Stata is in [`stata/analysis.do`](stata/analysis.do).

## Repository structure

```
├── src/analysis.py          cleaning, models, figures (Python)
├── stata/analysis.do        same pipeline in Stata
├── results/
│   ├── tables/              coefficients, odds ratios, marginal effects, fit
│   └── figures/             ROC curve, health by BMI class, odds ratios
├── report/                  original report (French, PDF)
└── data/README.md           data description and how to obtain it
```

## Notes

- Nervousness is coded on the same 4-level scale in both models. The original report used a gapped scale (1/3/4/5) in model 2, so its nervousness odds ratio there was slightly different (0.66 instead of 0.60). All other results match the report.
- The parallel-lines (proportional odds) assumption of the ordered logit has not been tested yet; a Brant test would be the next check.

---
Achraf El Achabi · Econometrics project, CY Cergy Paris Université · [LinkedIn](https://www.linkedin.com/in/achraf-el-achabi-a1bb6a311/)
