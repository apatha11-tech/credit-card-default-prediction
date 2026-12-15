# Credit Risk Intelligence v2
Educational portfolio demo by Aditya Pathak, with AI assistance for implementation, evaluation and documentation. Not for lending decisions.

Live demo: [https://aditya-credit-risk.streamlit.app](https://risklens-ai-analytics.streamlit.app/)

Run: `pip install -r requirements.txt` then `streamlit run app.py`. Tests: `python -m unittest -v test_model`.

Data: UCI Default of Credit Card Clients, https://doi.org/10.24432/C55S3H (30,000 historical records). The included CSV is the existing converted dataset. Original academic experiment is retained in results/ and credit_default_prediction.py.

V2 uses 19 financial features, stratified 50/15/15/20 fit/calibration/validation/test splits, sigmoid calibration on held-out scores and validation F2 threshold selection. Test threshold exploration is descriptive only. Calibration slightly worsens forest Brier score but improves logistic Brier score; recall gains trade off precision and accuracy. SHAP permutation explanations are approximate, relative to 40 training examples, and not causal. Excluding demographics does not establish fairness. Historical data do not establish modern applicability. See v2_metrics.csv for measured results. Streamlit UI and mobile layout require live verification.
