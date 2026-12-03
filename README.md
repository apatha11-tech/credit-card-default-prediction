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
