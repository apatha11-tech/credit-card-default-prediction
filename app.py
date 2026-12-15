import streamlit as st
import pandas as pd
import numpy as np
import json
from sklearn.calibration import calibration_curve
from model import ROOT, FEATURES, train, preset, predict, metrics
st.set_page_config(page_title='Credit Risk Intelligence',page_icon='📊',layout='wide')
@st.cache_resource
def load(): return train()
models,results,fit,yf,test,yt=load()
st.title('Credit Risk Intelligence')
st.caption('VERSION 2.0  /  MACHINE LEARNING LAB  /  HISTORICAL TAIWAN DATA')
st.info('Educational simulation only. Use fictional inputs. Not for lending decisions; calibration on historical data does not establish present-day reliability or fairness.')
name=st.sidebar.selectbox('Active model',list(models)); m,cal,t,pt,raw=models[name]
r=metrics(yt,pt,t)
a,b,c=st.columns(3); a.metric('Historical records','30,000'); b.metric('Test ROC-AUC',f'{r["auc"]:.3f}'); c.metric('Test recall at tuned threshold',f'{r["recall"]:.1%}')
page=st.radio('Workspace',['Scenario lab','Model evaluation','Data explorer'],horizontal=True)
if page=='Scenario lab':
    st.subheader('01 / Fictional scenario')
    for k,v in preset('Revolving').items(): st.session_state.setdefault(k,v)
    def apply(kind): st.session_state.update(preset(kind)); st.session_state.pop('scenario_result',None)
    cols=st.columns(3)
    for col,kind in zip(cols,['On-time','Revolving','Repeated delays']): col.button(kind,on_click=apply,args=(kind,),use_container_width=True)
    with st.form('scenario'):
        st.number_input('Credit limit (NT$)',10000,1000000,step=10000,key='LIMIT_BAL')
        for i,k in enumerate(FEATURES[1:7]):
            with st.expander(f'Month {i+1} · '+('most recent' if i==0 else 'historical'),expanded=i==0):
                st.selectbox('Repayment status',list(range(-2,9)),key=k,help='-2 no consumption; -1 paid duly; 0 revolving; positive values indicate delay')
                st.number_input('Bill (NT$)',-300000,2000000,step=1000,key=f'BILL_AMT{i+1}')
                st.number_input('Payment (NT$)',0,2000000,step=1000,key=f'PAY_AMT{i+1}')
        submit=st.form_submit_button('Analyze fictional scenario',type='primary')
    if submit: st.session_state['scenario_result']={k:st.session_state[k] for k in FEATURES}
    if 'scenario_result' in st.session_state:
        row=pd.DataFrame([st.session_state['scenario_result']]); p=predict(m,cal,row)
        st.subheader('02 / Scenario output'); st.metric('Calibrated historical model estimate',f'{p:.1%}'); st.progress(p)
        st.caption(f'Validation-selected threshold: {t:.2f}. Research classification: {"positive" if p>=t else "negative"}. Not a recommendation.')
        st.subheader('03 / Local SHAP explanation')
        import shap
        @st.cache_resource
        def get_explainer(model_name):
            mm,cc,*_=models[model_name]
            return shap.Explainer(lambda x:cc.predict_proba(mm.predict_proba(pd.DataFrame(x,columns=FEATURES))[:,1].reshape(-1,1))[:,1],fit.sample(40,random_state=42),algorithm='permutation',seed=42)
        sv=get_explainer(name)(row,max_evals=77)
        effects=pd.Series(sv.values[0],index=FEATURES).sort_values(key=abs,ascending=False)
        st.bar_chart(effects.head(10)); st.caption('Approximate SHAP contributions to calibrated score relative to a training background; not causal explanations.')
        report={'model':name,'calibrated_score':p,'threshold':t,'fictional_inputs':row.iloc[0].to_dict(),'shap_contributions':effects.to_dict(),'notice':'Educational only; not for lending decisions.'}
        st.download_button('Download scenario report (JSON)',json.dumps(report,indent=2),'scenario_report.json','application/json')
        lines=['Credit Risk Intelligence | Fictional scenario',f'Model: {name}',f'Calibrated score: {p:.1%}',f'Threshold: {t:.2f}',report['notice'],'','Inputs:']+[f'{k}: {v}' for k,v in report['fictional_inputs'].items()]+['','Approximate SHAP contributions:']+[f'{k}: {v:+.4f}' for k,v in effects.items()]
        st.download_button('Download readable report (TXT)', '\n'.join(lines), 'scenario_report.txt','text/plain')
elif page=='Model evaluation':
    st.subheader('Held-out test comparison'); st.dataframe(results.round(4),hide_index=True,use_container_width=True)
    st.caption('Threshold maximizes F2 on validation data only. Test results are descriptive; do not tune on them.')
    st.subheader('Threshold sensitivity (test, exploratory only)')
    q=st.slider('Explore threshold',.05,.95,float(round(t,2)),.01)
    st.dataframe(pd.DataFrame([metrics(yt,pt,q)]).round(4),hide_index=True)
    st.line_chart(pd.DataFrame([dict(threshold=x,**metrics(yt,pt,x)) for x in np.arange(.05,.96,.05)]).set_index('threshold')[['precision','recall','f1']])
    st.subheader('Calibration reliability'); curves=[]
    for label,p in [('Raw',raw),('Calibrated',pt)]:
        obs,avg=calibration_curve(yt,p,n_bins=10,strategy='uniform'); curves.append(pd.DataFrame({'mean score':avg,'observed fraction':obs,'series':label}))
    import altair as alt
    chart=alt.Chart(pd.concat(curves)).mark_line(point=True).encode(x='mean score:Q',y='observed fraction:Q',color='series:N'); ideal=alt.Chart(pd.DataFrame({'x':[0,1],'y':[0,1]})).mark_line(strokeDash=[5,5],color='gray').encode(x='x:Q',y='y:Q'); st.altair_chart(chart+ideal,use_container_width=True)
    old=ROOT/'results/metrics.json'
    if old.exists(): st.subheader('Original academic experiment'); st.dataframe(pd.DataFrame(json.loads(old.read_text())['results']).T)
else:
    st.subheader('Training data explorer'); st.bar_chart(yf.value_counts().rename(index={0:'No default',1:'Default'})); st.caption('Class counts in model fitting partition')
    st.bar_chart(fit.assign(default=yf).groupby('PAY_0').default.mean()); st.caption('Observed default fraction by latest repayment status'); st.markdown('[UCI dataset](https://doi.org/10.24432/C55S3H)')
