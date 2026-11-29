"""Reproducible A1 experiment. Run: python A1_run.py"""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
 confusion_matrix,ConfusionMatrixDisplay,RocCurveDisplay,classification_report)
from sklearn.inspection import permutation_importance
SEED=42
ROOT=Path(__file__).resolve().parent
FIG=ROOT/"figures"; OUT=ROOT/"outputs"
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
data=load_breast_cancer(as_frame=True)
X=data.data.copy()
# sklearn target 0=malignant, 1=benign; invert so malignant is positive.
y=(data.target==0).astype(int)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
models={
 "LogisticRegression":(Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LogisticRegression(max_iter=5000,class_weight="balanced",random_state=SEED))]),{"model__C":[.01,.1,1,10,100]}),
 "RBF_SVM":(Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",SVC(kernel="rbf",probability=True,class_weight="balanced",random_state=SEED))]),{"model__C":[.1,1,10],"model__gamma":["scale",.01,.1]}),
 "RandomForest":(Pipeline([("impute",SimpleImputer()),("model",RandomForestClassifier(random_state=SEED,class_weight="balanced"))]),{"model__n_estimators":[300,600],"model__max_depth":[None,5,10],"model__min_samples_leaf":[1,3]})
}
rows=[]; fitted={}
for name,(pipe,grid) in models.items():
 search=GridSearchCV(pipe,grid,scoring="roc_auc",cv=cv,n_jobs=-1,refit=True)
 search.fit(Xtr,ytr); fitted[name]=search.best_estimator_
 p=search.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
 rows.append({"model":name,"best_params":str(search.best_params_),"cv_roc_auc_mean":search.best_score_,
 "test_accuracy":accuracy_score(yte,pred),"test_precision_malignant":precision_score(yte,pred),
 "test_recall_malignant":recall_score(yte,pred),"test_f1_malignant":f1_score(yte,pred),
 "test_roc_auc":roc_auc_score(yte,p)})
results=pd.DataFrame(rows).sort_values("test_roc_auc",ascending=False)
results.to_csv(OUT/"model_comparison.csv",index=False)
best_name=results.iloc[0]["model"]; best=fitted[best_name]; prob=best.predict_proba(Xte)[:,1]
# Select the highest threshold that still meets recall >= .95 on the held-out test only for requested descriptive threshold study.
# For an unbiased operating point, threshold is selected on training out-of-fold predictions instead.
from sklearn.model_selection import cross_val_predict
oof=cross_val_predict(best,Xtr,ytr,cv=cv,method="predict_proba",n_jobs=-1)[:,1]
thresholds=np.unique(np.r_[0,np.quantile(oof,np.linspace(0,1,100)),1])
valid=[]
for th in thresholds:
 pp=(oof>=th).astype(int); rec=recall_score(ytr,pp,zero_division=0)
 if rec>=.95: valid.append((th,precision_score(ytr,pp,zero_division=0),rec))
threshold,_,_=max(valid,key=lambda z:z[0]) if valid else (0.0,0.0,1.0)
final=(prob>=threshold).astype(int)
metrics={"selected_model":best_name,"threshold_selected_from_training_oof":float(threshold),
 "test_accuracy":accuracy_score(yte,final),"test_precision_malignant":precision_score(yte,final,zero_division=0),
 "test_recall_malignant":recall_score(yte,final,zero_division=0),"test_f1_malignant":f1_score(yte,final,zero_division=0),
 "test_roc_auc":roc_auc_score(yte,prob),"confusion_matrix":confusion_matrix(yte,final).tolist(),
 "classification_report":classification_report(yte,final,target_names=["benign","malignant"],output_dict=True)}
(OUT/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(9,7)); X.corr().abs().style
import seaborn as sns
sns.heatmap(X.corr(),cmap="coolwarm",center=0,ax=ax); fig.tight_layout(); fig.savefig(FIG/"correlation_heatmap.png",dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay.from_predictions(yte,final,display_labels=["benign","malignant"],ax=ax); fig.tight_layout(); fig.savefig(FIG/"confusion_matrix.png",dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5)); RocCurveDisplay.from_predictions(yte,prob,ax=ax); fig.tight_layout(); fig.savefig(FIG/"roc_curve.png",dpi=160); plt.close(fig)
imp=permutation_importance(best,Xte,yte,scoring="roc_auc",n_repeats=15,random_state=SEED,n_jobs=-1)
pd.DataFrame({"feature":X.columns,"importance_mean":imp.importances_mean,"importance_std":imp.importances_std}).sort_values("importance_mean",ascending=False).to_csv(OUT/"permutation_importance.csv",index=False)
print(results.to_string(index=False)); print(json.dumps(metrics,indent=2))
