# ANLY 530 KA2 Weekly Food Demand Forecasting

Tripti Rijhwani, Harrisburg University of Science and Technology

The study compares the historical mean, ordinary least squares, two Ridge specifications, and histogram gradient boosting using chronological validation. It asks whether more complex models improve typical weekly forecasts and whether conclusions change with the forecast horizon or loss function.

## Reproduce

1. Download [Food Demand Forecasting](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting) from Kaggle. Follow the dataset's access and usage terms. Extract the labeled file to `data/train.csv` inside this folder. The benchmark CSV is excluded from this package. The file used in the study has 456,548 rows and SHA-256 `a2ed2d7c6905d63a9361d8dd35bc06c8a597831f7185644e0f33ad7bfe20cc81`.
2. With Python 3.12, create and activate an isolated environment, then install the pinned dependencies.
3. Run the script from this folder. The script creates or overwrites the generated files in `results/`. Allow several minutes for the rolling fits.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MPLBACKEND=Agg python ka2_analysis.py
```

For Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and run `python ka2_analysis.py` from this folder.

| Output | Manuscript evidence |
|---|---|
| `results/block_validation.csv` | Table 1. Group by model and average five fold-level MAE, RMSE, and bias values. |
| `results/demand_segments.csv` | Average errors by demand segment. Training-target tertiles define the cut points. |
| `results/rolling_validation.csv` | Rolling forecast week 57 through 116. Average weekly metrics by model and compare MAE week by week. The asymmetric score weights underforecasted units 2:1 relative to overforecasted units. |
| `results/rolling_mae.png` | Figure 1, one-week-ahead MAE by development week. |
| `results/holdout.csv` | Pooled metrics for the model selected using development block MAE. |

The final analysis was executed with Python 3.12.14. Gradient boosting uses random seed 42. Small numerical differences are possible across platforms and library builds. Plans for prices and promotions are assumed to be available at forecast time. The cost ratio is illustrative, and final holdout metrics apply to the selected model and this dataset.

This is the KA2 companion to the [original course repository](https://github.com/Tripti-2026/ANLY530-Food-Demand-Forecasting). To publish there, add this folder as `ka2/`. Run reproduction commands from `ka2/`.
