# Fatigue Crack Growth Rate Model (S355, XGBoost)

An XGBoost regression model that predicts log10 of fatigue crack growth rate (da/dN) from the stress intensity range (ΔK), the load ratio (R), a heat-affected-zone flag, and yield strength. It was trained on an S355 air datasheet, a multi-steel fatigue crack growth database, and the AM2022 additive-manufacturing database.

**Status:** the model is validated for structural steels and nickel-free additive-manufacturing alloys in air at room temperature. It is not valid for Ti-6Al-4V or IN625, and it is not reliable for load ratios below about 0. Its 90% prediction intervals are not yet calibrated (they cover about 78% of held-out points).

## Current results

| Measure | Result |
|---|---|
| Leave-one-alloy-out RMSE, 12 alloys (log10) | 0.522 ± 0.009 |
| Same, nested tuning | 0.520 |
| Mean-value baseline | 1.142 |
| 90% interval coverage (target 90%) | 78.2% |
| R = −1 holdout RMSE | 1.237 |

An RMSE of 0.52 corresponds to a typical error of about 3.3 times the measured rate.

## Files

### Use these

| File | Purpose |
|---|---|
| `S355_crack_growth_model_v4.ipynb` | Current notebook: baselines, nested tuning, prediction intervals, figures |
| `fcgr_utils.py` | Shared module: loading, splitting, fitting, evaluation, prediction |
| `AM2022_slim.csv.gz` | AM2022 data in the model's format (input) |
| `Database_slim.csv.gz` | Fatigue crack growth database in the model's format (input) |
| `material_properties_v2.csv` | Modulus, UTS and elongation by Test ID (input, used only for property tests) |
| `FCGR_Final_Project_Report.docx` | Final project report |

### Reference only

| File | Purpose |
|---|---|
| `S355_crack_growth_model_v3.ipynb` | Previous final notebook (no interval or baseline checks) |
| `S355_crack_growth_model_v2.ipynb` | Development record: tuning, feature tests, test-level model |
| `S355_crack_growth_model.ipynb` | First version, superseded; includes a linear baseline |

### Superseded, can be deleted

| File | Reason |
|---|---|
| `AM2022_formatted_for_model.csv` | Full version of the AM data (44 MB). Replaced by the slim file, which gives the same results. Too large to upload to Jupyter. |
| `Database_formatted.csv` | Full version of the database. Replaced by the slim file. |
| `material_properties.csv` | Earlier version without elongation. Replaced by `material_properties_v2.csv`. |

### Not in this folder

The notebooks also need `S355_FCGR_Air_Compiled.csv` (the original S355 datasheet), which must be placed in the same folder. The source workbooks `Database.xlsx` and `FatigueData-AM2022.xlsx` are needed only to regenerate the slim files.

### Generated when the notebook runs

`requirements.txt`, `xgb_seed0.json` to `xgb_seed4.json`, `xgb_all_alloys.json`, `training_ranges.json`, `xgb_q05.json`, `xgb_q50.json`, `xgb_q95.json`, and the figures in `figures_v4/`.

## Setup

Install the packages:

```
pip install xgboost scikit-learn pandas numpy matplotlib openpyxl
```

In a Jupyter cell, use `%pip install ...` instead. Restart the kernel after installing.

## Running the notebook

1. Place `S355_crack_growth_model_v4.ipynb`, `fcgr_utils.py`, `S355_FCGR_Air_Compiled.csv`, `Database_slim.csv.gz` and `AM2022_slim.csv.gz` in one folder.
2. Open the notebook and restart the kernel.
3. Run the cells from the top, in order. Each section depends on earlier ones.

The notebook has four switches at the top: `RUN_BASELINES`, `RUN_NESTED`, `RUN_INTERVALS` and `RUN_SCREEN_COMPARE`. Nested tuning and the screen comparison are the slowest. Set them to `False` for a quick run.

Section 1 prints a log of every removed row, with counts. Check that the final count is 35,614 rows, 188 tests and 26 alloys. A different count means the input files differ from those used for these results.

## Using the model

```python
from fcgr_utils import CrackGrowthModel, predict_spread

models = [CrackGrowthModel(model_path=f"xgb_seed{s}.json") for s in range(5)]
mean_log, sd_log = predict_spread(models, dK_MPa=[20], R_ratio=[0.1],
                                  yield_MPa=[355], is_HAZ=0)
print(10 ** mean_log)   # da/dN in mm/cycle
```

Inputs are ΔK in MPa√m, the R ratio, yield strength in MPa, and 1 for HAZ or 0 for base metal. Predictions outside the training range are flagged with a warning. Treat those as unreliable.

## Limitations

- **Scope:** air environment, room temperature, structural steels and nickel-free AM alloys. Heat treatment, geometry and corrosive environments are not modelled.
- **Load ratio:** the model cannot extrapolate to R below about 0 (R = −1 RMSE 1.24).
- **Intervals:** the quantile intervals are too narrow overall and unevenly calibrated across alloys.
- **Data:** most points are digitised from published plots. Several alloys have fewer than ten tests.
- **Rejected inputs:** K_max, per-test weighting, the test-level model, a training-only test screen, UTS, elongation and their combinations were tested and not adopted. See the report for the results.

## Data sources

- S355 air datasheet: 53 tests (compiled set).
- Fatigue crack growth database: 189 tests across several steel grades. 49 tests that duplicate the S355 set were removed.
- AM2022 additive-manufacturing database: 614 datasets, 263 used after filtering.

Ti-6Al-4V and IN625 are excluded from training, since they are outside the model's scope.
