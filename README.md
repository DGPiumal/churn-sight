# ChurnSight | Customer Intelligence
A Streamlit portfolio extension of Geethika Piumal's CSC3173 Artificial Intelligence programming assignment (University of Peradeniya, August 2026).

## Run locally
Use Python 3.12. From this directory:
```
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The inference artifacts and cleaned benchmark data are supplied. No training, GPU, login or API key is needed to run the demonstration. Do not load arbitrary model artifacts into this app.

## Portfolio dashboard
- Executive overview: contract, internet service and tenure filters, outcome counts and churn cohort charts.
- Risk studio: fictional profiles, two actual pretrained model scores, XGBoost TreeSHAP contribution chart, threshold-based alerts and illustrative retention actions.
- Model laboratory: same test partition, precision/recall/F1/ROC-AUC/accuracy, ROC and precision-recall curves, confusion matrices and validation permutation importance.
- Methodology: dataset, training process and limitations.

## Reproduce training
```
python -m pip install -r requirements-train.txt
python train.py
```
The training script uses the cleaned benchmark shipped in data/telco.csv, or the original CSV in original/ when present. It keeps the original selected XGBoost settings and the Keras MLP architecture, fits the feature encoder only on the fitting set, uses stratified 64/16/20 fit/validation/test partitions and class weighting, and selects each cutoff on validation only. The original report's metrics are shown separately. This re-evaluation is not independent external validation because the benchmark was previously explored. The MLP is exported as NumPy weights and verified against Keras predictions; inference does not import TensorFlow. Both outputs are uncalibrated weighted-model scores, not guaranteed probabilities.

## Streamlit Community Cloud
After checking the dataset license and approving public sharing of the cleaned dataset and model files, create a GitHub repository containing app.py, pipeline.py, train.py, requirements.txt, requirements-train.txt, data/, artifacts/, README.md, .gitignore and .streamlit/config.toml. Exclude the original notebook, train/install logs, and .venv.
Deploy app.py from that repository in Streamlit Community Cloud with Python 3.12. Test all four views in the deployed app before adding the live URL to LinkedIn.

## Dataset and responsible use
IBM Telco Customer Churn benchmark (7,043 rows; 7,032 usable after dropping blank TotalCharges). Source: user-supplied WA_Fn-UseC_-Telco-Customer-Churn.csv. Customer ID removed. Educational historical data only. Confirm license before public redistribution. Do not treat the demonstration as a production system, real business revenue data, causal analysis or as automated retention decisions.
