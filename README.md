## AI4Materials-Beta: Bandgap Prediction and EDA Pipeline

An end-to-end, script-first machine learning pipeline for materials informatics, focused on predicting bandgaps from composition-based features and performing explainable EDA. The project provides data preparation, feature engineering (e.g., Magpie descriptors), model training (Random Forest, XGBoost, SVR), evaluation, and visualization utilities.

### Key Features
- **Reproducible pipeline**: deterministic scripts `scripts/1_*` → `4_*` with saved artifacts in `results/`.
- **Composition featurization**: generates features from chemical formulas (Magpie-like statistics).
- **Multiple models**: Random Forest, XGBoost, SVR for regression; a Random Forest classifier example is included.
- **Explainability**: SHAP values and feature importance plots exported as CSV and PNG.
- **Ready-to-publish figures**: parity plots, ROC/confusion matrices, correlation heatmaps, PCA, and more under `results/figs/`.

### Repository Structure
```
AI4Materials-Beta/
├─ data/
│  ├─ mp_raw.csv                  # Raw/sampled materials records
│  ├─ features.csv                # Engineered features (generated)
│  └─ eda/                        # EDA CSV artifacts (correlations, SHAP, PCA)
├─ scripts/
│  ├─ 1_fetch_up.py               # Fetch/clean input data
│  ├─ 2_featurize_composition.py  # Build composition-based features
│  ├─ 2b_eda.py                   # EDA and analysis exports
│  ├─ 3_train_model.py            # Train regression/classification models
│  └─ 4_viz_and_eval.py           # Visualizations and evaluation summaries
├─ results/
│  ├─ models/                     # Trained models (.joblib)
│  ├─ figs/                       # Generated figures
│  ├─ regression_predictions.csv  # Predictions for regression tasks
│  ├─ regression_metrics.json     # Metrics summary for regression
│  └─ metrics.json                # Metrics summary (generic/classification)
├─ requirements.txt               # Pip dependencies
├─ enviroment.yml                 # Conda environment spec (note spelling)
└─ README.md
```

### Data
- Place your raw data as `data/mp_raw.csv` (sample files like `mp_sample_small.csv` included). The pipeline will create derived files such as `data/features.csv` and EDA exports under `data/eda/`.
- This repository already includes example results and figures in `results/` for quick reference.

### Setup
You can use either Conda or pip/venv.

#### Option A: Conda
```bash
conda env create -f enviroment.yml
conda activate ai4materials-beta
```

#### Option B: pip + venv (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Environment variables
- Obtain a Materials Project API key (`MP_API_KEY`) from their website.
- Set it before running `scripts/1_fetch_up.py`:
  - PowerShell: `setx MP_API_KEY "your_key_here"`
  - Current session only: `$env:MP_API_KEY = "your_key_here"`
  - Or use a `.env` file (see `.env.example`).

### Usage
Run the pipeline step by step. Adjust paths as needed.

1) Fetch/prepare data
```bash
python scripts/1_fetch_up.py
```

2) Generate composition features
```bash
python scripts/2_featurize_composition.py
```

3) Exploratory data analysis (optional but recommended)
```bash
python scripts/2b_eda.py
```

4) Train models
```bash
python scripts/3_train_model.py
```

5) Visualize and evaluate
```bash
python scripts/4_viz_and_eval.py
```

Outputs will be placed under `results/` (models, metrics, predictions, and figures). EDA CSVs are saved to `data/eda/` and mirrors under `eda/` for convenience.

### Models and Explainability
- Trained regressors: `results/models/regressor_RandomForest.joblib`, `regressor_XGBoost.joblib`, `regressor_SVR.joblib`.
- Classifier example: `results/models/classifier_rf.joblib`.
- Feature importance and SHAP summaries: see `results/figs/*feature_importance*.png`, `*shap_summary*.png`, and CSVs in `data/eda/`.

### Reproducibility Tips
- Ensure the same dependency set is used (`enviroment.yml` or `requirements.txt`).
- Seed control is applied where relevant inside the training scripts.
- For deterministic behavior across platforms, prefer the Conda environment.

### Notes
- The `notebooks/` folder is currently unused; the workflow is script-first.
- The Conda environment name is `ai4materials-beta` (as defined in `enviroment.yml`).

### License
If you plan to open-source, consider adding a license (e.g., MIT). Otherwise, keep this section as-is.

### Citation
If you use this work in academic outputs, please cite your repository URL and the models used (Random Forest/XGBoost/SVR), and optionally include SHAP for explainability.


