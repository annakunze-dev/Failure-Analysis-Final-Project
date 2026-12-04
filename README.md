# Fatigue Crack Growth Rate Model (S355, XGBoost)

An XGBoost regression model that predicts log10 of fatigue crack growth rate (da/dN) from the stress intensity range (ΔK), the load ratio (R), a heat-affected-zone flag, and yield strength. It was trained on an S355 air datasheet, a multi-steel fatigue crack growth database, and the AM2022 additive-manufacturing database.

**Status:** validated for structural steels and nickel-free additive-manufacturing alloys in air at room temperature. Not valid for Ti-6Al-4V or IN625, and not reliable for load ratios below about 0. The 90% prediction intervals are not yet calibrated: they cover about 78% of held-out points.

## Results

| Measure | Result |
|---|---|
| Leave-one-alloy-out RMSE, 12 alloys (log10) | 0.522 ± 0.009 |
| Same, with nested tuning | 0.520 |
| Mean-value baseline | 1.142 |
| 90% interval coverage (target 90%) | 78.2% |
| R = −1 holdout RMSE | 1.237 |

An RMSE of 0.52 corresponds to a typical error of about 3.3 times the measured rate.

## Repository layout

```
Failure-Analysis-Final-Project/
├── README.md
├── requirements.txt                 created when the notebook runs
├── notebooks/
│   ├── S355_crack_growth_model_v4.ipynb    current notebook
│   └── history/
│       ├── S355_crack_growth_model_v2.ipynb    development record
│       └── S355_crack_growth_model_v3.ipynb    previous final version
├── src/
│   └── fcgr_utils.py                shared module
├── data/
│   ├── S355_FCGR_Air_Compiled.csv   original S355 datasheet (supply this file)
│   ├── AM2022_slim.csv.gz           AM2022 data in the model's format
│   ├── Database_slim.csv.gz         fatigue crack growth database in the model's format
│   └── material_properties_v2.csv   modulus, UTS and elongation by Test ID (property tests only)
├── models/                          trained models, created when the notebook runs
├── figures/                         report figures, created when the notebook runs
└── report/
    └── FCGR_Final_Project_Report.docx
```

**Notes**

- The v4 notebook reads data from `../data/`, imports the module from `../src/`, and writes models to `../models/` and figures to `../figures/`. Run it from the `notebooks/` folder.
- The history notebooks were written for a flat folder, so they use the old paths and will not run as they are. They are kept as a record of the development.

## Setup

Install the packages:

```
pip install xgboost scikit-learn pandas numpy matplotlib openpyxl
```

In a Jupyter cell, use `%pip install ...` instead, then restart the kernel.

## Running the notebook

1. Place `S355_FCGR_Air_Compiled.csv` in `data/`. It is not included in the repository, so it must be supplied.
2. Open `notebooks/S355_crack_growth_model_v4.ipynb`.
3. Restart the kernel and run the cells from the top, in order. Each section depends on earlier ones.

The notebook has four switches at the top: `RUN_BASELINES`, `RUN_NESTED`, `RUN_INTERVALS` and `RUN_SCREEN_COMPARE`. Nested tuning and the screen comparison are the slowest. Set them to `False` for a quick run.

Section 1 prints a log of every removed row, with counts. Check that the final count is 35,614 rows, 188 tests and 26 alloys. A different count means the input files differ from those used for these results.

## Using the model

Run from the `notebooks/` folder:

```python
import sys
sys.path.insert(0, "../src")
from fcgr_utils import CrackGrowthModel, predict_spread

models = [CrackGrowthModel(model_path=f"../models/xgb_seed{s}.json",
                           ranges_path="../models/training_ranges.json") for s in range(5)]
mean_log, sd_log = predict_spread(models, dK_MPa=[20], R_ratio=[0.1],
                                  yield_MPa=[355], is_HAZ=0)
print(10 ** mean_log)   # da/dN in mm/cycle
```

Inputs are ΔK in MPa√m, the R ratio, yield strength in MPa, and 1 for HAZ or 0 for base metal. Predictions outside the training range are flagged with a warning. Treat those as unreliable.

## Limitations

- **Scope:** air environment, room temperature, structural steels and nickel-free AM alloys. Heat treatment, geometry and corrosive environments are not modelled.
- **Load ratio:** the model cannot extrapolate to R below about 0 (R = −1 holdout RMSE 1.24).
- **Intervals:** the quantile intervals are too narrow overall and unevenly calibrated across alloys.
- **Data:** most points are digitised from published plots. Several alloys have fewer than ten tests.
- **Rejected inputs:** K_max, per-test weighting, the test-level model, a training-only test screen, UTS, elongation and their combinations were tested and not adopted. See the report.

## Data sources

- **S355 air datasheet:** 53 tests (compiled set). Supplied separately.
- **Fatigue crack growth database:** 189 tests across several steel grades. The 49 tests that duplicate the S355 set are removed.
- **AM2022 additive-manufacturing database:** 614 datasets, 263 used after filtering.

Ti-6Al-4V and IN625 are excluded from training, since they are outside the model's scope.

The `*_slim` files keep only the columns the model uses, so they are smaller than the source workbooks. Regenerate them from the source workbooks if the data changes.
