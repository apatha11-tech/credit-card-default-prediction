from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
import json
ROOT=Path(__file__).parent
FEATURES=['LIMIT_BAL','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']+[f'BILL_AMT{i}' for i in range(1,7)]+[f'PAY_AMT{i}' for i in range(1,7)]
def train(path):
    df=pd.read_csv(path) if str(path).endswith('.csv') else pd.read_excel(path,header=1).rename(columns=lambda c:c)
    if 'default' not in df: df=df.rename(columns={df.columns[-1]:'default'})
    X=df[FEATURES]; y=df.default
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=150,min_samples_leaf=10,random_state=42,n_jobs=2)
    model.fit(a,c)
    return model,a,b,c,d
if __name__=='__main__':
    m,a,b,c,d=train(ROOT/'data.csv'); p=m.predict_proba(b)[:,1]; pred=m.predict(b)
    cv=cross_validate(m,a,c,cv=StratifiedKFold(3,shuffle=True,random_state=42),scoring=['roc_auc','recall','f1'])
    result={'accuracy':accuracy_score(d,pred),'auc':roc_auc_score(d,p),'precision':precision_score(d,pred),'recall':recall_score(d,pred),'f1':f1_score(d,pred),'cv':{k:v.tolist() for k,v in cv.items() if k.startswith('test_')}}
    (ROOT/'demo_metrics.json').write_text(json.dumps(result,indent=2)); print(result)
