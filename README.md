# Credit Card Default Prediction
Aditya Pathak — Machine Learning Final Project

## Reproduce
Download the original ZIP from https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip (UCI dataset DOI: https://doi.org/10.24432/C55S3H).

```bash
python -m pip install -r requirements.txt
python credit_default_prediction.py 'default+of+credit+card+clients.zip' --out results
```
The script also accepts the extracted XLS workbook or an XLSX conversion. The report experiment was executed using an XLSX conversion of the supplied original workbook because xlrd was unavailable in the execution environment. The ZIP/XLS reading branch requires xlrd and was not tested here. Results use a stratified 80/20 split with seed 42 and fixed model settings. See results/metrics.json and the six PNG figures. No dataset is bundled; download it from UCI.

AI acknowledgement: ChatGPT assisted with planning, code, execution, figures, interpretation and report drafting.

## Interactive portfolio demo
Run `python -m pip install -r requirements.txt` then `streamlit run app.py`. Deploy on Streamlit Community Cloud using app.py and Python 3.12. The bundled data.csv is a derived copy of the UCI dataset (Yeh, 2009, CC BY 4.0, https://doi.org/10.24432/C55S3H), retaining 19 financial predictors and the outcome, excluding ID and four demographic variables. The original experiment and its results remain separate. Run `python model.py` to reproduce the demo metrics and three-fold training cross-validation. The app trains the demo model on startup and caches it. Educational use only; scores are not calibrated or suitable for lending decisions. Excluding demographic features does not guarantee fairness. AI assisted with implementation and documentation of this upgrade.
