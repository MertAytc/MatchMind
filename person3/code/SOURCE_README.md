> Preserved from the supplied source ZIP. Its commands use the ZIP’s original folder layout; use [the repository run instructions](../README.md) for paths after integration.

# MatchMind – Person 3 TabNet Code

This is an organized reconstruction of the TabNet workflow used in the project, based on the recorded code logic, configurations, and results. It is **not a byte-for-byte export of the original Kaggle notebook**. Export the original `.ipynb` from Kaggle as well if an exact record of every executed cell is required.

## Inputs
Place these files in `data/`:
- `bet365_train.parquet`
- `bet365_test.parquet`

The target column must be `target`, with labels `Away Win`, `Draw`, `Home Win`.

## Install
`pip install -r requirements.txt`

Install a PyTorch build compatible with your CUDA environment separately if using a GPU.

## Scripts
- `src/tabnet_pipeline.py`: preprocessing, final training/test evaluation, missingness, Draw diagnostics, model comparison utilities.
- `src/synthetic_analysis.py`: real-vs-synthetic distribution and correlation analysis.

Run:
```bash
python src/tabnet_pipeline.py missingness --train data/bet365_train.parquet
python src/tabnet_pipeline.py final-test --train data/bet365_train.parquet --test data/bet365_test.parquet
python src/tabnet_pipeline.py draw-diagnostics --predictions outputs/test_predictions.csv
python src/tabnet_pipeline.py compare --input data/model_fold_macro_f1.csv
python src/synthetic_analysis.py --real data/bet365_train.parquet --synthetic data/smotenc_synthetic_only.parquet
```

## Recorded configuration
36 predictors: 25 numeric and 11 categorical. Target mapping: Away Win=0, Draw=1, Home Win=2.
Selected TabNet parameters: `n_d=8`, `n_a=8`, `n_steps=5`, `gamma=1.3`, `lambda_sparse=0.0001`, `cat_emb_dim=1`, Adam learning rate `0.02`.
Final holdout model: 24 epochs, batch size 1024, virtual batch size 128, seed 42.
Preprocessing is fit on training data only. Test data is not used for tuning or early stopping.

## Recorded project results
CV Macro-F1 mean 0.3872 (std 0.0085). Final test Accuracy 0.5215, Macro-F1 0.3837, Weighted-F1 0.4401. Draw recall on test: 0.0000.

These are recorded results, not guaranteed outputs from rerunning in a different environment.
