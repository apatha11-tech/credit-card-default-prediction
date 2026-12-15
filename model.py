from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss
ROOT=Path(__file__).parent
FEATURES=['LIMIT_BAL','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']+[f'BILL_AMT{i}' for i in range(1,7)]+[f'PAY_AMT{i}' for i in range(1,7)]
def metrics(y,p,t):
    z=p>=t
    return dict(accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z),f1=f1_score(y,z),auc=roc_auc_score(y,p),brier=brier_score_loss(y,p))
def preset(kind):
    limit,status,bill,payment={'On-time':(150000,-1,15000,15000),'Revolving':(150000,0,45000,5000),'Repeated delays':(100000,2,80000,1000)}[kind]
    return dict(zip(FEATURES,[limit]+[status]*6+[bill]*6+[payment]*6))
def train(path=ROOT/'data.csv'):
    df=pd.read_csv(path); X=df[FEATURES]; y=df['default']
    a,test,c,yt=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    fit,hold,yf,yh=train_test_split(a,c,test_size=.375,random_state=43,stratify=c)
    cal,val,yc,yv=train_test_split(hold,yh,test_size=.5,random_state=44,stratify=yh)
    models={}; results=[]
    for name,m in [('Random forest',RandomForestClassifier(n_estimators=150,min_samples_leaf=10,random_state=42,n_jobs=2)),('Logistic regression',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)))]:
        m.fit(fit,yf)
        raw=lambda x:m.predict_proba(x)[:,1]
        calibrator=LogisticRegression(C=1000).fit(raw(cal).reshape(-1,1),yc)
        prob=lambda x:calibrator.predict_proba(raw(x).reshape(-1,1))[:,1]
        pv=prob(val); pt=prob(test); thresholds=np.arange(.05,.96,.01)
        # maximize validation F2, emphasizing recall
        from sklearn.metrics import fbeta_score
        t=float(max(thresholds,key=lambda q:fbeta_score(yv,pv>=q,beta=2,zero_division=0)))
        models[name]=(m,calibrator,t,pt,raw(test))
        for label,p,q in [('Raw / 0.50',raw(test),.5),('Calibrated / 0.50',pt,.5),('Calibrated / tuned',pt,t)]: results.append(dict(model=name,setting=label,threshold=q,**metrics(yt,p,q)))
    return models,pd.DataFrame(results),fit,yf,test,yt

def predict(m,cal,row):
    return float(cal.predict_proba(m.predict_proba(row[FEATURES])[:,1].reshape(-1,1))[0,1])
