# Handgrip strength asymmetry, measurement error and mortality in older adults (NHANES 2011–2014)

Analysis code for the article *Handgrip strength asymmetry and mortality in older adults: measurement error, mathematical coupling and prognostic value* (Cengiz Ölmez, Ordu University).

The code reproduces every number, table and figure curve in the article from the public NHANES files. No data are included in this repository; all input files are free to download from the National Center for Health Statistics (NCHS).

## 1. Download the data

Put the following 16 files in a folder named `data/` at the top of the repository.

NHANES 2011–2012 (cycle G) and 2013–2014 (cycle H), SAS transport files:

| File | Content | 2011–2012 | 2013–2014 |
|---|---|---|---|
| DEMO | Demographics, survey weights and design | `DEMO_G.xpt` | `DEMO_H.xpt` |
| MGX | Grip strength test | `MGX_G.xpt` | `MGX_H.xpt` |
| BMX | Body measures | `BMX_G.xpt` | `BMX_H.xpt` |
| SMQ | Smoking | `SMQ_G.xpt` | `SMQ_H.xpt` |
| MCQ | Medical conditions | `MCQ_G.xpt` | `MCQ_H.xpt` |
| DIQ | Diabetes | `DIQ_G.xpt` | `DIQ_H.xpt` |
| PAQ | Physical activity | `PAQ_G.xpt` | `PAQ_H.xpt` |

The files are listed on the NHANES pages for each cycle (https://wwwn.cdc.gov/nchs/nhanes/). Direct links follow this pattern:

- `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.xpt`
- `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DEMO_H.xpt`

Public-use linked mortality files (follow-up to 31 December 2019), from https://www.cdc.gov/nchs/data-linkage/mortality-public.htm:

- `NHANES_2011_2012_MORT_2019_PUBLIC.dat`
- `NHANES_2013_2014_MORT_2019_PUBLIC.dat`

## 2. Run the analysis

Python 3.10 or later with NumPy, pandas and SciPy:

```
pip install -r requirements.txt
python code/run_analysis.py --data data --out results
```

The run takes less than a minute. It writes to `results/`:

| File | Content |
|---|---|
| `summary.json` | Sample flow, follow-up, selection, measurement error (with bootstrap CIs; raw-ratio ICC also without the top 1%), spline tests, extreme ratios |
| `table1_characteristics.csv` | Table 1 |
| `table2_hazard_ratios.csv` | Table 2 (four-group model; \|log(R/L)\| adjusted for weakness, mean, weaker-hand or stronger-hand strength; raw ratio; thresholds and categories) |
| `table3_consistency.csv` | Table 3 (consistency across trials, with and without adjustment for \|log(R/L)\|) |
| `table4_sensitivity.csv` | Table 4 (sensitivity analyses, each adjusted for weakness or for mean strength) |
| `figure1_spline_curves.csv` | Hazard ratio curves plotted in Figure 1 (adjusted for weakness or for mean strength) |
| `figure1_ratio_distribution.csv` | Ratio and weight per participant, for the distribution bars in Figure 1 |
| `simulations.csv` | Error-only simulations and 12 latent-difference scenarios (Laplace, t, normal × 4 error scenarios) with Monte Carlo SEs |
| `analysis_data_for_R.csv` | Analysis file used by the R check below |

Discrimination (Harrell's C, survey-weighted, with a bootstrap of primary sampling units within strata) of models with maximal grip strength alone, with the weaker hand or |log(R/L)| added (equivalent reparameterisations), and with mean log strength:

```
python code/discrimination.py --data data --out results --nboot 500
```

It writes `discrimination_c_index.csv` and `discrimination_delta_c.csv` (takes about 10 minutes).

## 3. Independent check in R (optional)

The main Cox models and the proportional hazards tests (cut points at 36, 48 and 60 months, both outcomes) can be repeated with the `survey` package:

```
Rscript code/validate_survey.R results/analysis_data_for_R.csv
```

The hazard ratios and standard errors agree with the Python results.

## Methods in brief

- **Sample:** adults aged 60 years or older, eligible for mortality linkage, who completed the grip test on both hands and had complete covariate data (n = 2,954).
- **Asymmetry:** asymmetry ratio = highest value of the stronger hand / highest value of the weaker hand. Survival models use |log(R/L)| per 0.1 log units (the log of this ratio; no capping).
- **Overall strength:** mean of log right-hand and log left-hand maximal strength (per 0.1 log units). Because the ratio is mathematically coupled to the strength of each hand, models are run with adjustment for binary weakness and, separately, for mean strength.
- **Selection:** inverse probability of inclusion weights from a survey-weighted logistic model among the 3,624 eligible participants.
- **Survey design:** four-year examination weights (WTMEC2YR/2), strata (SDMVSTRA) and primary sampling units (SDMVPSU). Variances are Taylor-linearised from the weighted score residuals over the full design, so subpopulation analyses keep all strata and PSUs. Confidence intervals use the t distribution with PSUs minus strata degrees of freedom.
- **Cox models:** Breslow ties; cause-specific models for cardiovascular mortality (heart disease or cerebrovascular disease as leading underlying cause).
- **Splines:** restricted cubic splines of |log(R/L)| with knots at the 5th, 35th, 65th and 95th percentiles; reference ratio 1.05.
- **Hand sides:** in the MGX files, hand 1 is the hand tested first; `MGATHAND` gives its side (1 right, 2 left).
- **Simulations:** latent differences from Laplace, t (4 df) or normal distributions, scale calibrated to the observed prevalence at 1.10; fixed random seeds (`SEED` in `run_analysis.py`), 50 replicates per participant; reliability CIs from 1,000 bootstrap resamples.

Code files:

- `code/build_dataset.py` – reads and merges the NHANES and mortality files and defines all variables
- `code/svycox.py` – survey-weighted Cox model, spline basis, ICC and helper functions
- `code/run_analysis.py` – all analyses
- `code/discrimination.py` – C-index comparison of models with one or both hands
- `code/validate_survey.R` – check of the main models in R

## Citation

If you use this code, please cite the article and this archive (see `CITATION.cff`).

## Licence

MIT (see `LICENSE`).
