"""A2: reproducible UCI concrete-strength regression experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

SEED=42
ROOT=Path(__file__).resolve().parent
FIG=ROOT/"figures"; OUT=ROOT/"outputs"
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
ds=fetch_ucirepo(id=165)
Xraw=ds.data.features.copy()
y=ds.data.targets.iloc[:,0].astype(float).rename("strength_mpa")
X=Xraw.copy()
lower={str(c).lower().strip():c for c in X.columns}
def find(term):
    for k,v in lower.items():
        if term in k:return v
    raise KeyError(f"Cannot identify {term}: {list(X.columns)}")
cement=find("cement"); water=find("water"); age=find("age")
X["water_cement_ratio"]=X[water]/X[cement].replace(0,np.nan)
X["log_age"]=np.log1p(X[age])
# Dataset statistics and EDA
stats={"n_samples":int(len(X)),"n_original_features":int(Xraw.shape[1]),"n_engineered_features":int(X.shape[1]-Xraw.shape[1]),
       "target_min":float(y.min()),"target_median":float(y.median()),"target_mean":float(y.mean()),"target_max":float(y.max()),
       "missing_values":{str(k):int(v) for k,v in Xraw.isna().sum().items()}}
(OUT/"dataset_statistics.json").write_text(json.dumps(stats,indent=2))
Xraw.describe().T.join(y.describe().rename("target")).to_csv(OUT/"summary_statistics.csv")
fig,axes=plt.subplots(3,3,figsize=(12,9))
for ax,col in zip(axes.flat,Xraw.columns):
    ax.hist(Xraw[col],bins=25);ax.set_title(str(col),fontsize=8)
fig.tight_layout();fig.savefig(FIG/"feature_histograms.png",dpi=160);plt.close(fig)
corr=X.assign(strength_mpa=y).corr(numeric_only=True)
fig,ax=plt.subplots(figsize=(9,7));sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm",center=0,ax=ax);fig.tight_layout();fig.savefig(FIG/"correlation_heatmap.png",dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4))
axes[0].scatter(X[age],y,alpha=.35);axes[0].set(xlabel="Age (days)",ylabel="Strength (MPa)",title="Strength vs age")
axes[1].scatter(X[water]/X[cement],y,alpha=.35);axes[1].set(xlabel="Water/cement ratio",ylabel="Strength (MPa)",title="Strength vs water/cement")
fig.tight_layout();fig.savefig(FIG/"target_relationships.png",dpi=160);plt.close(fig)

# Fixed 80/20 split; identical rows across all model and feature ablation comparisons.
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=SEED)
cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
models={
 "LinearRegression":(Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LinearRegression())]),{}),
 "PolynomialRidge":(Pipeline([("impute",SimpleImputer()),("poly",PolynomialFeatures(include_bias=False)),("scale",StandardScaler()),("model",Ridge())]),{"poly__degree":[1,2,3],"model__alpha":[0.1,1,10,100]}),
 "RandomForest":(Pipeline([("impute",SimpleImputer()),("model",RandomForestRegressor(random_state=SEED,n_jobs=-1))]),{"model__n_estimators":[200,400],"model__max_depth":[None,10,20],"model__min_samples_leaf":[1,2,4]}),
 "HistGradientBoosting":(Pipeline([("impute",SimpleImputer()),("model",HistGradientBoostingRegressor(random_state=SEED))]),{"model__learning_rate":[0.03,0.08,0.12],"model__max_iter":[150,300],"model__max_leaf_nodes":[15,31]})
}
rows=[];fitted={};searches={}
for name,(pipe,grid) in models.items():
    if grid:
        search=GridSearchCV(pipe,grid,scoring="neg_root_mean_squared_error",cv=cv,n_jobs=-1,refit=True,return_train_score=True)
        search.fit(Xtr,ytr);best=search.best_estimator_;cvmean=-float(search.best_score_);cvstd=float(search.cv_results_["std_test_score"][search.best_index_])
        params=search.best_params_;searches[name]=search
    else:
        best=pipe.fit(Xtr,ytr);scores=-cross_val_score(best,Xtr,ytr,scoring="neg_root_mean_squared_error",cv=cv,n_jobs=-1)
        cvmean=float(scores.mean());cvstd=float(scores.std());params={}
    fitted[name]=best;p=best.predict(Xte)
    rows.append({"model":name,"best_params":json.dumps(params,default=str),"cv_rmse_mean":cvmean,"cv_rmse_std":cvstd,
      "test_mae":mean_absolute_error(yte,p),"test_rmse":mean_squared_error(yte,p)**.5,"test_r2":r2_score(yte,p)})
results=pd.DataFrame(rows).sort_values("test_rmse");results.to_csv(OUT/"model_comparison.csv",index=False)
best_name=results.sort_values("cv_rmse_mean").iloc[0]["model"];best=fitted[best_name];pred=best.predict(Xte)
metrics={"selected_model":best_name,"test_mae":float(mean_absolute_error(yte,pred)),"test_rmse":float(mean_squared_error(yte,pred)**.5),"test_r2":float(r2_score(yte,pred)),
         "train_size":len(Xtr),"test_size":len(Xte),"seed":SEED}
(OUT/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(6,5));ax.scatter(yte,pred,alpha=.55);lims=[min(yte.min(),pred.min()),max(yte.max(),pred.max())];ax.plot(lims,lims,"--");ax.set(xlabel="Actual strength (MPa)",ylabel="Predicted strength (MPa)",title="Predicted vs actual");fig.tight_layout();fig.savefig(FIG/"predicted_vs_actual.png",dpi=160);plt.close(fig)
resid=yte-pred
fig,ax=plt.subplots(figsize=(6,5));ax.scatter(pred,resid,alpha=.55);ax.axhline(0,ls="--");ax.set(xlabel="Predicted strength (MPa)",ylabel="Residual (MPa)",title="Residual plot");fig.tight_layout();fig.savefig(FIG/"residuals.png",dpi=160);plt.close(fig)
err=pd.DataFrame({"age_days":Xte[age].values,"actual":yte.values,"predicted":pred,"absolute_error":np.abs(resid.values)})
err.groupby(pd.cut(err.age_days,[0,7,28,90,365,10000],include_lowest=True)).absolute_error.agg(["count","mean","median"]).to_csv(OUT/"error_by_age.csv")
# Required feature engineering comparison: best model family, same split and same test observations.
raw_model=fitted[best_name]
raw_train=Xraw.loc[Xtr.index];raw_test=Xraw.loc[Xte.index]
# Refit the selected estimator family and its selected hyperparameters on raw features.
raw_train=Xraw.loc[Xtr.index];raw_test=Xraw.loc[Xte.index]
raw_steps=[("impute",SimpleImputer())]
if best_name=="PolynomialRidge":
    raw_steps += [("poly",PolynomialFeatures(include_bias=False,degree=best.named_steps["poly"].degree)),("scale",StandardScaler())]
elif best_name=="LinearRegression":
    raw_steps += [("scale",StandardScaler())]
raw_steps.append(("model",clone(best.named_steps["model"])))
raw_est=Pipeline(raw_steps).fit(raw_train,ytr)
raw_pred=raw_est.predict(raw_test)
ablation={"selected_model":best_name,"same_test_rows":True,
 "raw_features_rmse":float(mean_squared_error(yte,raw_pred)**.5),
 "engineered_features_rmse":float(mean_squared_error(yte,pred)**.5)}
(OUT/"feature_engineering_comparison.json").write_text(json.dumps(ablation,indent=2))
perm=permutation_importance(best,Xte,yte,n_repeats=10,random_state=SEED,scoring="neg_root_mean_squared_error",n_jobs=-1)
pd.DataFrame({"feature":X.columns,"importance_mean":perm.importances_mean,"importance_std":perm.importances_std}).sort_values("importance_mean",ascending=False).to_csv(OUT/"permutation_importance.csv",index=False)
print(results.to_string(index=False));print(metrics);print(ablation)
