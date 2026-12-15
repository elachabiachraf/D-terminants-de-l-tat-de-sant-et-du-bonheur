*==============================================================================
* Determinants of self-rated health and happiness - Stata version
*
* Same pipeline as src/analysis.py:
*   1. sample restrictions and recoding
*   2. descriptive statistics and chi2 tests
*   3. Model 1: logit on poor self-rated health
*   4. Model 2: ordered logit on happiness
*
* Run from the repository root:  do stata/analysis.do
*==============================================================================

clear all
set more off

use "data/raw/2010_base1.dta", clear

*------------------------------------------------------------------------------
* 1. Data preparation
*------------------------------------------------------------------------------
* Some categorical variables are stored as text in the source file
foreach v in etatleg etasante nerveu decourag heureux fume vugene {
    capture confirm string variable `v'
    if !_rc destring `v', replace
}

* Sample: drop missing BMI (69 obs) and marital status 6-7 (4 obs) -> 2,594
drop if missing(imc)
drop if inlist(etatleg, 6, 7)
count

* Outcome of model 1: poor self-rated health (fair, poor, very poor)
gen poor_health = (etasante >= 3) if !missing(etasante)
label define lbl_health 0 "Good or very good" 1 "Fair or poor", replace
label values poor_health lbl_health

* BMI in WHO classes
gen bmi_class = 1 if imc < 18.5
replace bmi_class = 2 if imc >= 18.5 & imc < 25
replace bmi_class = 3 if imc >= 25 & imc < 30
replace bmi_class = 4 if imc >= 30 & !missing(imc)
label define lbl_bmi 1 "Underweight" 2 "Normal" 3 "Overweight" 4 "Obese", replace
label values bmi_class lbl_bmi

* Smoking: 1 daily, 2 occasionally, 3 never (higher = smokes less)
gen smoking = fume

* No GP visit in the last 12 months
gen no_gp_visit = (vugene == 2) if !missing(vugene)

* Nervousness and discouragement: merge the two smallest categories,
* 1 often, 2 sometimes, 3 rarely, 4 never (higher = better)
recode nerveu   (1 2 = 1) (3 = 2) (4 = 3) (5 = 4), gen(calm)
recode decourag (1 2 = 1) (3 = 2) (4 = 3) (5 = 4), gen(not_discouraged)

* Outcome of model 2: 1 happy all the time ... 4 rarely or never (higher = less happy)
recode heureux (4 5 = 4), gen(unhappiness)

*------------------------------------------------------------------------------
* 2. Descriptive statistics
*------------------------------------------------------------------------------
summarize age, detail
tab poor_health
tab bmi_class poor_health, col chi2
tab unhappiness poor_health, col chi2

*------------------------------------------------------------------------------
* 3. Model 1: logit on poor self-rated health
*------------------------------------------------------------------------------
logit poor_health bmi_class age smoking no_gp_visit calm
estimates store m1

logit, or                          // odds ratios
margins, dydx(*)                   // average marginal effects
estat classification               // share correctly classified (cut-off 0.5)
lroc, nograph                      // area under the ROC curve

*------------------------------------------------------------------------------
* 4. Model 2: ordered logit on happiness
*------------------------------------------------------------------------------
* Full specification: smoking is not significant ...
ologit unhappiness poor_health age smoking calm not_discouraged

* ... so the retained model drops it
ologit unhappiness poor_health age calm not_discouraged
estimates store m2
ologit, or

* Marginal effects on the probability of each happiness level
margins, dydx(*) predict(outcome(1))
margins, dydx(*) predict(outcome(4))
