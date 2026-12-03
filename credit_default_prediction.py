import argparse, pathlib, json, zipfile, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay

def main():
 p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--out',default='results'); a=p.parse_args(); out=pathlib.Path(a.out); out.mkdir(exist_ok=True,parents=True)
 path=pathlib.Path(a.dataset)
 if path.suffix=='.zip':
  with zipfile.ZipFile(path) as z: df=pd.read_excel(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.xls')))),header=1)
 else: df=pd.read_excel(path,header=1)
 df=df.rename(columns={df.columns[-1]:'default'}); X=df.drop(columns=['ID','default']); y=df.default
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 # Pool undocumented category codes into other; preserve valid payment codes.
 for frame in (Xtr,Xte):
  frame['EDUCATION']=frame.EDUCATION.where(frame.EDUCATION.isin([1,2,3,4]),4)
  frame['MARRIAGE']=frame.MARRIAGE.where(frame.MARRIAGE.isin([1,2,3]),3)
  frame['SEX']=frame.SEX.astype(str); frame['EDUCATION']=frame.EDUCATION.astype(str); frame['MARRIAGE']=frame.MARRIAGE.astype(str)
 Xtr=pd.get_dummies(Xtr,dtype=int); Xte=pd.get_dummies(Xte,dtype=int).reindex(columns=Xtr.columns,fill_value=0)
 def save(name): plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=150); plt.close()
 ytr.value_counts().sort_index().plot.bar(rot=0,color=['#466985','#b36a45']); plt.xticks([0,1],['No default','Default']); plt.ylabel('Training clients'); save('balance')
 train=df.loc[Xtr.index]; train.boxplot(column='LIMIT_BAL',by='default',showfliers=False); plt.suptitle(''); plt.title('Credit limit by outcome (training)'); plt.ylabel('NT dollars'); save('limit')
 rates=train.groupby('PAY_0').default.agg(['mean','size']); rates['mean'].plot.bar(color='#466985'); plt.ylabel('Observed default proportion'); plt.xlabel('Most recent repayment status'); save('status')
 cols=['LIMIT_BAL','AGE','PAY_0','PAY_2','BILL_AMT1','BILL_AMT2','PAY_AMT1','PAY_AMT2','default']; corr=train[cols].corr(); fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(cols)),cols,rotation=45,ha='right'); ax.set_yticks(range(len(cols)),cols); fig.colorbar(im); save('correlation')
 models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'Decision tree':DecisionTreeClassifier(max_depth=6,min_samples_leaf=50,random_state=42), 'Random forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=10,random_state=42,n_jobs=-1)}
 results={}; fig,ax=plt.subplots(figsize=(7,5));
 for name,m in models.items():
  m.fit(Xtr,ytr); pred=m.predict(Xte); prob=m.predict_proba(Xte)[:,1]; results[name]={'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred),'recall':recall_score(yte,pred),'f1':f1_score(yte,pred),'auc':roc_auc_score(yte,prob),'train_accuracy':accuracy_score(ytr,m.predict(Xtr)),'matrix':confusion_matrix(yte,pred).tolist()}; RocCurveDisplay.from_predictions(yte,prob,name=name,ax=ax)
 ax.plot([0,1],[0,1],'--',color='gray'); save('roc')
 imp=pd.Series(models['Random forest'].feature_importances_,index=Xtr.columns).nlargest(10).sort_values(); imp.plot.barh(color='#466985'); plt.xlabel('Mean decrease in impurity'); save('importance')
 stats={'shape':list(df.shape),'missing':int(df.isna().sum().sum()),'duplicates_without_id':int(df.drop(columns='ID').duplicated().sum()),'default_count':int(y.sum()),'train':len(ytr),'test':len(yte),'train_defaults':int(ytr.sum()),'test_defaults':int(yte.sum()),'limit_medians':train.groupby('default').LIMIT_BAL.median().to_dict(),'rates':rates.to_dict(),'importance':imp.to_dict(),'results':results,'baseline':float(1-yte.mean())}; (out/'metrics.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2))
if __name__=='__main__': main()
