# Handgrip strength asymmetry, measurement error and mortality in older adults (NHANES 2011–2014)

Analysis code for the article *Handgrip strength asymmetry and mortality in older adults: the role of measurement error and threshold choice* (Cengiz Ölmez, Ordu University).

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
| `summary.json` | Sample flow, follow-up, measurement error, spline tests, dominance analysis, E-values |
| `table1_characteristics.csv` | Table 1 |
| `table2_hazard_ratios.csv` | Table 2 (four-group, continuous, threshold and category models) |
| `table3_consistency.csv` | Table 3 (consistency across trials, with and without adjustment for the ratio) |
| `table4_sensitivity.csv` | Table 4 (sensitivity analyses) |
| `figure1_spline_curves.csv` | Hazard ratio curves plotted in Figure 1 |
| `simulations.csv` | Error-only and misclassification simulations |
| `analysis_data_for_R.csv` | Analysis file used by the R check below |

## 3. Independent check in R (optional)

The main Cox models and the proportional hazards tests can be repeated with the `survey` package:

```
Rscript code/validate_survey.R results/analysis_data_for_R.csv
```

The hazard ratios and standard errors agree with the Python results.

## Methods in brief

- **Sample:** adults aged 60 years or older, eligible for mortality linkage, who completed the grip test on both hands and had complete covariate data (n = 2,954).
- **Asymmetry ratio:** highest value of the stronger hand divided by the highest value of the weaker hand.
- **Survey design:** four-year examination weights (WTMEC2YR/2), strata (SDMVSTRA) and primary sampling units (SDMVPSU). Variances are Taylor-linearised from the weighted score residuals over the full design, so subpopulation analyses keep all strata and PSUs. Confidence intervals use the t distribution with PSUs minus strata degrees of freedom.
- **Cox models:** Breslow ties; cause-specific models for cardiovascular mortality (heart disease or cerebrovascular disease as leading underlying cause).
- **Splines:** restricted cubic splines with knots at the 5th, 35th, 65th and 95th percentiles of the ratio; reference ratio 1.05.
- **Hand sides:** in the MGX files, hand 1 is the hand tested first; `MGATHAND` gives its side (1 right, 2 left).
- **Simulations:** fixed random seeds (`SEED` in `run_analysis.py`), 50 replicates per participant.

Code files:

- `code/build_dataset.py` – reads and merges the NHANES and mortality files and defines all variables
- `code/svycox.py` – survey-weighted Cox model, spline basis, ICC and helper functions
- `code/run_analysis.py` – all analyses
- `code/validate_survey.R` – check of the main models in R

## Citation

If you use this code, please cite the article and this archive (see `CITATION.cff`).

## Licence

MIT (see `LICENSE`).
