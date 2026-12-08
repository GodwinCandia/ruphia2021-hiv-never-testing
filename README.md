# RUPHIA 2021: predicting who has never tested for HIV

Analysis code for the manuscript on HIV never-testing among refugees in Uganda, using the Uganda Refugee Population-based HIV Impact Assessment (RUPHIA) 2021.

**Outcome.** Never tested for HIV (`evertested` = 2). The sample is 2,770 participants aged 15 years and older (427 adolescents aged 15–17) in refugee settlements in West Nile and Southwestern Uganda. 805 had never tested, a weighted prevalence of 31.0%.

**Predictors (17).** Age group, region, country of origin, time in settlement, education, wealth quintile, marital status, religion, work in the last 12 months, health-facility visit in the last 12 months, sexual activity, 2+ lifetime partners, sex and pregnancy history, alcohol use, chronic condition, PHQ-2 > 3 and GAD-2 > 3.
Excluded because they would leak the outcome, or are not known before a test: every HIV testing, self-testing, diagnosis, care, ART and PMTCT/ANC-testing variable, `hfhivtstoffer`, and biomarker HIV status.

**Design.** Interview weight `intwt0`. Variance unit `varunit` (40 enumeration areas, single stratum).
**Validation.** 5-fold cross-validation that holds out whole clusters (`varunit`), repeated 20 times with different cluster splits. All metrics are survey-weighted.
**Models.** Weighted logistic regression (baseline) and weighted gradient boosting (HistGradientBoosting, fixed modest settings).

## Cluster cross-validated performance (mean over 20 repeats)
| Metric | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC | 0.840 | 0.842 |
| PR-AUC (baseline 0.31) | 0.703 | 0.722 |
| Brier score | 0.145 | 0.142 |
| Calibration intercept | 0.02 | 0.02 |
| Calibration slope | 0.88 | 0.93 |
| Sensitivity at 80% specificity | 0.72 | 0.73 |
| Sensitivity at 90% specificity | 0.55 | 0.56 |

Gradient boosting adds almost nothing over logistic regression. For a manuscript or a screening tool, the simpler logistic model is easier to justify.

## Strongest predictors (weighted aOR, cluster-robust 95% CI)
- Aged 50+ vs 25–34: 5.2 (3.2–8.5). Aged 15–19: 3.0 (1.6–5.7).
- No health-facility visit in the last 12 months: 3.6 (2.7–4.9).
- Never married vs married: 3.1 (2.1–4.6).
- Never had sex vs sex in the last 12 months: 3.4 (1.9–6.0).
- Southwestern vs West Nile: 2.2 (1.5–3.2).
- Women who have ever been pregnant vs men: 0.46 (0.36–0.58). This probably reflects HIV testing during antenatal care.
- Highest wealth quintile: 0.61 (0.41–0.90). Worked in the last 12 months: 0.63 (0.45–0.89).

SHAP ranking for the boosting model: marital status, age, facility visit, sexual activity, sex and pregnancy, country of origin.

## Data availability
**No RUPHIA data are included in this repository.** The PHIA Project data-use agreement does not allow the data to be redistributed. To reproduce the analysis:

1. Register on the PHIA Project data portal: https://phia-data.icap.columbia.edu
2. Request the Uganda Refugee Population-based HIV Impact Assessment (RUPHIA) 2021 datasets.
3. Put the adult individual interview file, `ruphia2021adultind.dta`, in the `data/` folder of this repository.

The `data/` folder and all common data file types are listed in `.gitignore`, so the data file cannot be committed by accident. Everything in `outputs/` is aggregate (counts, percentages, model coefficients and performance metrics). No individual records are included.

## How to run (Python)
1. Use Python 3.10 or newer (`python3 --version`).
2. Clone the repository and install the packages:
   ```bash
   git clone https://github.com/GodwinCandia/ruphia2021-hiv-never-testing.git
   cd ruphia2021-hiv-never-testing
   python3 -m pip install -r requirements.txt
   ```
3. Put `ruphia2021adultind.dta` in `data/` (see above).
4. Run the model. It takes about 1 to 3 minutes:
   ```bash
   python3 never_tested_model.py
   ```
5. Optionally, rebuild the manuscript figures (participant flow diagram and forest plot):
   ```bash
   python3 make_manuscript_figures.py
   ```

Results are written to `outputs/`. Re-running overwrites them and gives the same numbers every time, because the random seeds are fixed. The original data file is only read, never changed. If the data are somewhere else, pass the folders yourself:
`python3 never_tested_model.py "<folder with ruphia2021adultind.dta>" "<output folder>"`

## Files
- `never_tested_model.py`: the full pipeline. It covers data preparation, the weighted logistic regression and gradient boosting, the cluster cross-validation, the odds ratios, SHAP, and all tables and figures.
- `make_manuscript_figures.py`: makes the participant flow diagram and the forest plot, and copies Figure 2 and Figure S1 into `outputs/manuscript_figures/`.
- `data/`: where you put the RUPHIA data file. It is empty in this repository.
- `requirements.txt`: the Python packages needed.
- `outputs/table1_*`: weighted % never tested by each characteristic.
- `outputs/table2_*`: survey-weighted adjusted odds ratios. This is the full model.
- `outputs/table3_*`: cross-validated performance.
- `outputs/table4_*`: SHAP importance.
- `outputs/tableS2_*`: performance by subgroup.
- `outputs/tableS3_*`: missing data.
- `outputs/tableS4_*`: risk thresholds.
- `outputs/fig1_*`: ROC, precision-recall and calibration curves.
- `outputs/fig2_*`: SHAP beeswarm plot.
- `outputs/run_info.json`: sample size, prevalence and run settings.

## Caveats
- The confidence intervals use cluster-robust SEs with one stratum. They approximate Taylor linearisation but do not apply the 39 design degrees of freedom.
- All validation is internal. No external refugee dataset is available to test the model on.
- The outcome is self-reported.

## Licence
The code is released under the MIT Licence (see `LICENSE`). The licence does not cover the RUPHIA data, which remain subject to the PHIA Project data-use terms.
