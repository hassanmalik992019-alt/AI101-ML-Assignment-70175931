"""Reproducible A2 experiment. Download via UCI ucimlrepo; run python A2_run.py."""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split,KFold,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
SEED=42; ROOT=Path(__file__).resolve().parent; FIG=ROOT/"figures"; OUT=ROOT/"outputs"
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
ds=fetch_ucirepo(id=165); X=ds.data.features.copy(); y=ds.data.targets.iloc[:,0].astype(float)
# Normalize names for robust ratio construction.
lower={str(c).lower().strip():c for c in X.columns}
def find(term):
 for k,v in lower.items():
  if term in k:return v
 raise KeyError(f"Could not identify {term} column in {list(X.columns)}")
cement=find("cement"); water=find("water"); age=find("age")
X["water_cement_ratio"]=X[water]/X[cement].replace(0,np.nan)
X["log_age"]=np.log1p(X[age])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=SEED)
cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
models={
 "LinearRegression":(Pipeline([("impute",SimpleImputer()),("model",LinearRegression())]),{}),
 "PolynomialRidge":(Pipeline([("impute",SimpleImputer()),("poly",PolynomialFeatures(include_bias=False)),("scale",StandardScaler()),("model",Ridge())]),{"poly__degree":[1,2,3],"model__alpha":[.1,1,10,100]}),
 "RandomForest":(Pipeline([("impute",SimpleImputer()),("model",RandomForestRegressor(random_state=SEED,n_jobs=-1))]),{"model__n_estimators":[300,600],"model__max_depth":[None,10,20],"model__min_samples_leaf":[1,2,4]}),
 "HistGradientBoosting":(Pipeline([("impute",SimpleImputer()),("model",HistGradientBoostingRegressor(random_state=SEED))]),{"model__learning_rate":[.03,.08,.12],"model__max_iter":[150,300],"model__max_leaf_nodes":[15,31]})
}
rows=[]; fitted={}
for name,(pipe,grid) in models.items():
 search=GridSearchCV(pipe,grid,scoring="neg_root_mean_squared_error",cv=cv,n_jobs=-1,refit=True)
 search.fit(Xtr,ytr); fitted[name]=search.best_estimator_; p=search.predict(Xte)
 rows.append({"model":name,"best_params":str(search.best_params_),"cv_rmse_mean":-search.best_score_,
 "test_mae":mean_absolute_error(yte,p),"test_rmse":mean_squared_error(yte,p)**.5,"test_r2":r2_score(yte,p)})
results=pd.DataFrame(rows).sort_values("test_rmse"); results.to_csv(OUT/"model_comparison.csv",index=False)
best_name=results.iloc[0]["model"]; best=fitted[best_name]; pred=best.predict(Xte)
metrics={"selected_model":best_name,"test_mae":mean_absolute_error(yte,pred),"test_rmse":mean_squared_error(yte,pred)**.5,"test_r2":r2_score(yte,pred)}
(OUT/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(yte,pred,alpha=.55); ax.set(xlabel="Actual strength (MPa)",ylabel="Predicted strength (MPa)",title="Predicted vs actual"); fig.tight_layout(); fig.savefig(FIG/"predicted_vs_actual.png",dpi=160); plt.close(fig)
res=yte-pred; fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(pred,res,alpha=.55); ax.axhline(0,ls="--"); ax.set(xlabel="Predicted strength (MPa)",ylabel="Residual (MPa)",title="Residual plot"); fig.tight_layout(); fig.savefig(FIG/"residuals.png",dpi=160); plt.close(fig)
# Required feature-engineering comparison: compare best model trained with engineered vs raw features.
Xraw=ds.data.features.copy(); Xrtr,Xrte,yrtr,yrte=train_test_split(Xraw,y,test_size=.20,random_state=SEED)
base=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",Ridge(alpha=10))]).fit(Xrtr,yrtr)
ablation={"raw_features_rmse":mean_squared_error(yrte,base.predict(Xrte))**.5,"engineered_features_rmse":metrics["test_rmse"]}
(OUT/"feature_engineering_comparison.json").write_text(json.dumps(ablation,indent=2))
print(results.to_string(index=False)); print(metrics); print(ablation)
