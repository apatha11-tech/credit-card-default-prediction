import json
import pandas as pd
import streamlit as st
from model import ROOT, FEATURES, train
st.set_page_config(page_title='Credit Risk Intelligence',page_icon='📊',layout='wide')
@st.cache_resource
def load(): return train(ROOT/'data.csv')
st.title('Credit Risk Intelligence')
st.caption('Educational ML portfolio • Historical Taiwan credit data • Not for lending decisions')
m,a,b,c,d=load()
metrics=json.loads((ROOT/'demo_metrics.json').read_text())
x,y,z=st.columns(3); x.metric('Records',f'{len(a)+len(b):,}'); y.metric('Demo test ROC-AUC',f'{metrics["auc"]:.3f}'); z.metric('Demo recall',f'{metrics["recall"]:.1%}')
t1,t2,t3=st.tabs(['Scenario simulator','Model evaluation','Data exploration'])
with t1:
    st.info('Use fictional scenarios only. No personal data is needed. Scores are uncalibrated model estimates, not credit decisions.')
    with st.form('scenario'):
        limit=st.number_input('Credit limit (NT$)',10000,1000000,150000,step=10000)
        cols=st.columns(3); row={'LIMIT_BAL':limit}
        for i,k in enumerate(FEATURES[1:7]):
            with cols[i%3]:
                st.markdown(f'**Month {i+1} (1 = most recent)**')
                row[k]=st.selectbox('Repayment status',list(range(-2,9)),index=2,key=k,help='-2: no consumption; -1: paid duly; 0: revolving credit; positive: months delayed')
                row[f'BILL_AMT{i+1}']=st.number_input('Bill (NT$)',-300000,2000000,45000,step=1000,key=f'b{i}')
                row[f'PAY_AMT{i+1}']=st.number_input('Payment (NT$)',0,2000000,5000,step=1000,key=f'p{i}')
        submit=st.form_submit_button('Analyze fictional scenario',type='primary')
    if submit:
        score=float(m.predict_proba(pd.DataFrame([row])[FEATURES])[0,1]); st.metric('Estimated default score',f'{score:.1%}'); st.progress(score); st.caption('This is a model score, not a calibrated probability or recommendation. Individual explanations are not provided.')
    st.subheader('Global feature importance'); st.bar_chart(pd.Series(m.feature_importances_,index=FEATURES).nlargest(10))
with t2:
    st.subheader('Original academic experiment (23 predictors)')
    old=json.loads((ROOT/'results/metrics.json').read_text()); st.dataframe(pd.DataFrame(old['results']).T[['accuracy','precision','recall','f1','auc']]); st.image(str(ROOT/'results/roc.png'))
    st.subheader('New demo model (19 financial predictors)'); st.write('Age, sex, education and marital status excluded. This does not establish fairness.'); st.dataframe(pd.DataFrame([{k:v for k,v in metrics.items() if k!='cv'}])); st.write('Three-fold stratified cross-validation on training partition'); st.dataframe(pd.DataFrame(metrics['cv'])); st.write('Low recall, historical data, possible proxy bias and lack of calibration limit applicability.')
with t3:
    st.subheader('Training data exploration'); st.bar_chart(c.value_counts().rename(index={0:'No default',1:'Default'})); st.bar_chart(a.assign(default=c).groupby('PAY_0').default.mean()); st.caption('Observed training default fraction by most recent repayment status'); st.markdown('[Original UCI dataset](https://doi.org/10.24432/C55S3H)')
