"""B1 reproducible fraud detection; place Kaggle CSV in data/."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import precision_recall_fscore_support,average_precision_score,roc_auc_score,confusion_matrix,precision_recall_curve
SEED=42; ROOT=Path(__file__).resolve().parent; D=ROOT/"data"; O=ROOT/"outputs"; F=ROOT/"figures"; O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
paths=list(D.glob("*.csv"))
if not paths: raise FileNotFoundError("Download Kaggle shivamb/real-or-fake-fake-jobposting-prediction CSV into this data/ folder.")
df=pd.read_csv(paths[0]); target="fraudulent"
if target not in df: raise ValueError(f"Expected target {target}; columns={list(df.columns)}")
df=df.drop_duplicates().reset_index(drop=True); y=df[target].astype(int)
textcols=[c for c in ["title","company_profile","description","requirements","benefits"] if c in df]
if not textcols: raise ValueError("Expected one or more job text columns.")
df["__text__"]=df[textcols].fillna("").astype(str).agg(" ".join,axis=1)
df["__textlen__"]=df["__text__"].str.len(); df["__wordcount__"]=df["__text__"].str.split().str.len()
drop=[target]+textcols
X=df.drop(columns=drop,errors="ignore")
cat=[c for c in X.select_dtypes(include=["object","category"]).columns if c!="__text__"]
num=[c for c in X.columns if c not in cat+["__text__"]]
tr,tmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
va,te,yv,yte=train_test_split(tmp,ytmp,test_size=.50,random_state=SEED,stratify=ytmp)
def prep(mode):
 transformers=[]
 if mode in ("structured","combined"):
  if num: transformers.append(("num",Pipeline([("imp",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler(with_mean=False))]),num))
  if cat: transformers.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",min_frequency=5))]),cat))
 if mode in ("text","combined"): transformers.append(("text",TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2,sublinear_tf=True),"__text__"))
 return ColumnTransformer(transformers,remainder="drop")
rows=[]; best=None
for mode in ["structured","text","combined"]:
 for name,clf in [("LogisticRegression",LogisticRegression(max_iter=2000,class_weight="balanced")),("LinearSVC",LinearSVC(class_weight="balanced"))]:
  pipe=Pipeline([("features",prep(mode)),("clf",clf)]); pipe.fit(tr,ytr)
  # threshold selection on validation; LinearSVC uses decision scores, LR probabilities.
  score=pipe.decision_function(va) if hasattr(pipe,"decision_function") else pipe.predict_proba(va)[:,1]
  thresholds=np.unique(np.quantile(score,np.linspace(0,1,101)))
  opts=[]
  for th in thresholds:
   pv=(score>=th).astype(int); p,r,f,_=precision_recall_fscore_support(yv,pv,average="binary",zero_division=0)
   opts.append((f,th,p,r))
  _,th,_,_=max(opts)
  ts=pipe.decision_function(te) if hasattr(pipe,"decision_function") else pipe.predict_proba(te)[:,1]
  pt=(ts>=th).astype(int); p,r,f,_=precision_recall_fscore_support(yte,pt,average="binary",zero_division=0)
  rows.append({"features":mode,"model":name,"threshold":float(th),"precision_fraud":p,"recall_fraud":r,"f1_fraud":f,"pr_auc":average_precision_score(yte,ts),"roc_auc":roc_auc_score(yte,ts)})
res=pd.DataFrame(rows);res.to_csv(O/"ablation_model_comparison.csv",index=False)
bestrow=res.sort_values("f1_fraud",ascending=False).iloc[0]
metrics=bestrow.to_dict();(O/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(6,5));ax.bar(res.features+"\n"+res.model,res.f1_fraud);ax.set_ylabel("Fraud F1");ax.tick_params(axis="x",rotation=35);fig.tight_layout();fig.savefig(F/"ablation_f1.png",dpi=160);plt.close(fig)
print(res.to_string(index=False));print("Always-real accuracy:",float((yte==0).mean()));print(metrics)
