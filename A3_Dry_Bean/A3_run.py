"""Reproducible A3 experiment. Run python A3_run.py."""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
SEED=42; ROOT=Path(__file__).resolve().parent; FIG=ROOT/"figures"; OUT=ROOT/"outputs"
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
ds=fetch_ucirepo(id=602); X=ds.data.features.copy(); y=ds.data.targets.iloc[:,0].astype(str)
Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
Xv,Xte,yv,yte=train_test_split(Xtmp,ytmp,test_size=.50,random_state=SEED,stratify=ytmp)
models={
 "LogisticRegression":Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LogisticRegression(max_iter=3000,C=1,class_weight=None))]),
 "RBF_SVM":Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",SVC(C=10,gamma="scale",class_weight="balanced"))]),
 "RandomForest":Pipeline([("impute",SimpleImputer()),("model",RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=SEED,n_jobs=-1))])
}
rows=[]; fitted={}
for name,m in models.items():
 m.fit(Xtr,ytr); fitted[name]=m; p=m.predict(Xv)
 rows.append({"model":name,"validation_accuracy":accuracy_score(yv,p),"validation_macro_f1":f1_score(yv,p,average="macro")})
bestname=max(rows,key=lambda r:r["validation_macro_f1"])["model"]; best=fitted[bestname]
# One final test evaluation after validation model choice.
pred=best.predict(Xte); labels=sorted(y.unique())
pr,rc,f1,_=precision_recall_fscore_support(yte,pred,labels=labels,zero_division=0)
metrics={"selected_model":bestname,"test_accuracy":accuracy_score(yte,pred),"test_macro_f1":f1_score(yte,pred,average="macro"),
 "test_weighted_f1":f1_score(yte,pred,average="weighted"),"labels":labels,
 "per_class":{str(k):{"precision":float(a),"recall":float(b),"f1":float(c)} for k,a,b,c in zip(labels,pr,rc,f1)},
 "confusion_matrix":confusion_matrix(yte,pred,labels=labels).tolist()}
(OUT/"validation_comparison.json").write_text(json.dumps(rows,indent=2)); (OUT/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(10,8)); sns.heatmap(X.corr(numeric_only=True),cmap="coolwarm",center=0,ax=ax); fig.tight_layout(); fig.savefig(FIG/"correlation.png",dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(metrics["confusion_matrix"],annot=True,fmt="d",xticklabels=labels,yticklabels=labels,ax=ax); ax.set(xlabel="Predicted",ylabel="Actual"); fig.tight_layout(); fig.savefig(FIG/"confusion_matrix.png",dpi=160); plt.close(fig)
# PCA study uses train-fitted scaler and PCA, evaluates validation split to select k.
sc=StandardScaler().fit(Xtr); Xt=sc.transform(Xtr); Xval=sc.transform(Xv)
pca=PCA(n_components=16,random_state=SEED).fit(Xt); Ztr=pca.transform(Xt); Zv=pca.transform(Xval)
pca_rows=[]
for k in [2,4,8,16]:
 clf=RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=SEED,n_jobs=-1).fit(Ztr[:,:k],ytr)
 pv=clf.predict(Zv[:,:k]); pca_rows.append({"components":k,"validation_macro_f1":f1_score(yv,pv,average="macro")})
pd.DataFrame(pca_rows).to_csv(OUT/"pca_macro_f1.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(json.dumps(metrics,indent=2)); print(pca_rows)
