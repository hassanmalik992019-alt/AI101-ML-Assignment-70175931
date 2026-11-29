from pathlib import Path
import json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import joblib
warnings.filterwarnings("ignore")
SEED=42
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"; FIG=OUT/"figures"; FIG.mkdir(parents=True,exist_ok=True)
def rmse(a,b): return float(np.sqrt(mean_squared_error(a,b)))
def main():
    np.random.seed(SEED)
    ds=fetch_ucirepo(id=165)
    X0=ds.data.features.copy()
    X0.columns=["cement","slag","fly_ash","water","superplasticizer","coarse_aggregate","fine_aggregate","age"]
    y0=ds.data.targets.iloc[:,0].rename("strength")
    raw=pd.concat([X0,y0],axis=1)
    raw_n=len(raw); missing=int(raw.isna().sum().sum()); duplicates=int(raw.duplicated().sum())
    data=raw.drop_duplicates().dropna(subset=["strength"]).reset_index(drop=True)
    X=data.drop(columns="strength").copy()
    X["water_cement_ratio"]=X.water/X.cement
    X["log_age"]=np.log1p(X.age)
    y=data.strength.astype(float)
    Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=SEED)
    Xv,Xte,yv,yte=train_test_split(Xtmp,ytmp,test_size=.50,random_state=SEED)
    cols=list(X.columns)
    scale=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),cols)])
    tree=ColumnTransformer([("num",SimpleImputer(strategy="median"),cols)])
    models={
      "Mean baseline":(Pipeline([("prep",tree),("model",DummyRegressor())]),{}),
      "Linear regression":(Pipeline([("prep",scale),("model",LinearRegression())]),{}),
      "Ridge regression":(Pipeline([("prep",scale),("model",Ridge())]),{"model__alpha":[.1,1,10,100]}),
      "Random forest":(Pipeline([("prep",tree),("model",RandomForestRegressor(random_state=SEED,n_jobs=-1))]),{"model__n_estimators":[200,400],"model__max_depth":[None,12,24],"model__min_samples_leaf":[1,2]}),
      "Histogram gradient boosting":(Pipeline([("prep",tree),("model",HistGradientBoostingRegressor(random_state=SEED))]),{"model__learning_rate":[.05,.1],"model__max_iter":[150,250],"model__max_leaf_nodes":[15,31]})
    }
    fitted={}; params={}; vals=[]
    cv=KFold(n_splits=3,shuffle=True,random_state=SEED)
    for name,(pipe,grid) in models.items():
        print("Fitting",name)
        if grid:
            search=GridSearchCV(pipe,grid,scoring="neg_root_mean_squared_error",cv=cv,n_jobs=-1)
            search.fit(Xtr,ytr); best=search.best_estimator_; params[name]=search.best_params_
        else:
            best=pipe.fit(Xtr,ytr); params[name]="No search parameters"
        pv=best.predict(Xv)
        vals.append({"model":name,"MAE_MPa":mean_absolute_error(yv,pv),"RMSE_MPa":rmse(yv,pv),"R2":r2_score(yv,pv)})
        fitted[name]=best
    val=pd.DataFrame(vals).sort_values("RMSE_MPa"); winner=val.iloc[0]["model"]
    rows=[]
    for name,model in fitted.items():
        pred=model.predict(Xte)
        rows.append({"model":name,"MAE_MPa":mean_absolute_error(yte,pred),"RMSE_MPa":rmse(yte,pred),"R2":r2_score(yte,pred)})
    test=pd.DataFrame(rows).sort_values("RMSE_MPa")
    val.to_csv(OUT/"validation_results.csv",index=False); test.to_csv(OUT/"test_results.csv",index=False)
    (OUT/"hyperparameters.json").write_text(json.dumps(params,indent=2,default=str))
    stats={"dataset":"UCI Concrete Compressive Strength (ID 165)","raw_rows":raw_n,"duplicates_removed":duplicates,"missing_cells_before_cleaning":missing,"cleaned_rows":len(data),"features_after_engineering":len(cols),"target_min_MPa":float(y.min()),"target_max_MPa":float(y.max()),"target_mean_MPa":float(y.mean()),"target_std_MPa":float(y.std()),"train_rows":len(Xtr),"validation_rows":len(Xv),"test_rows":len(Xte),"seed":SEED,"selected_model":winner}
    (OUT/"dataset_statistics.json").write_text(json.dumps(stats,indent=2))
    pred=fitted[winner].predict(Xte); resid=yte.to_numpy()-pred
    plots=[
      ("target_distribution.png",lambda:(plt.hist(y,bins=30,edgecolor="black"),plt.xlabel("Strength (MPa)"),plt.ylabel("Count"),plt.title("Target distribution"))),
      ("actual_vs_predicted.png",lambda:(plt.scatter(yte,pred,alpha=.7),plt.plot([min(yte.min(),pred.min()),max(yte.max(),pred.max())],[min(yte.min(),pred.min()),max(yte.max(),pred.max())],"--"),plt.xlabel("Actual MPa"),plt.ylabel("Predicted MPa"),plt.title("Actual vs predicted"))),
      ("residuals.png",lambda:(plt.scatter(pred,resid,alpha=.7),plt.axhline(0,linestyle="--"),plt.xlabel("Predicted MPa"),plt.ylabel("Residual MPa"),plt.title("Residual plot")))
    ]
    for filename,draw in plots:
        plt.figure(figsize=(8,5)); draw(); plt.tight_layout(); plt.savefig(FIG/filename,dpi=180); plt.close()
    corr=data.corr(numeric_only=True)
    plt.figure(figsize=(10,8)); plt.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1,aspect="auto"); plt.colorbar()
    plt.xticks(range(len(corr)),corr.columns,rotation=70,ha="right"); plt.yticks(range(len(corr)),corr.columns); plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig(FIG/"correlation_matrix.png",dpi=180); plt.close()
    pi=permutation_importance(fitted[winner],Xte,yte,n_repeats=10,random_state=SEED,scoring="neg_root_mean_squared_error")
    imp=pd.DataFrame({"feature":cols,"importance_mean":pi.importances_mean,"importance_std":pi.importances_std}).sort_values("importance_mean",ascending=False)
    imp.to_csv(OUT/"permutation_importance.csv",index=False)
    top=imp.head(10).sort_values("importance_mean")
    plt.figure(figsize=(8,5)); plt.barh(top.feature,top.importance_mean,xerr=top.importance_std); plt.xlabel("Permutation importance"); plt.tight_layout(); plt.savefig(FIG/"permutation_importance.png",dpi=180); plt.close()
    pd.DataFrame({"actual_MPa":yte.to_numpy(),"predicted_MPa":pred,"absolute_error_MPa":abs(resid)}).to_csv(OUT/"test_predictions.csv",index=False)
    joblib.dump(fitted[winner],OUT/"best_model.joblib")
    baseline=test[test.model=="Mean baseline"].iloc[0]; best=test[test.model==winner].iloc[0]
    rows_md="\n".join("| {model} | {MAE_MPa:.3f} | {RMSE_MPa:.3f} | {R2:.3f} |".format(**r) for r in rows)
    report=f"""# Task A2 — Predicting Concrete Compressive Strength

## 1. Introduction
This project estimates concrete compressive strength in MPa from mixture proportions and curing age. The model selected by validation RMSE was **{winner}**. Its held-out test RMSE was **{best.RMSE_MPa:.3f} MPa**, MAE **{best.MAE_MPa:.3f} MPa**, and R² **{best.R2:.3f}**.

## 2. Problem Statement
Given cement, slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate and curing age, learn a supervised regression function to predict compressive strength in MPa. RMSE and MAE quantify error; R² describes explained variance.

## 3. Dataset Used
UCI Concrete Compressive Strength, dataset ID 165, accessed using ucimlrepo: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength . Initial rows: {raw_n}; exact duplicate rows removed: {duplicates}; missing cells before cleaning: {missing}; cleaned rows: {len(data)}. Predictors are mixture ingredients and age; the target is measured compressive strength.

## 4. Dataset Statistics
| Property | Value |
|---|---:|
| Samples after cleaning | {len(data)} |
| Numeric predictors after engineering | {len(cols)} |
| Target range | {y.min():.2f}–{y.max():.2f} MPa |
| Target mean ± SD | {y.mean():.2f} ± {y.std():.2f} MPa |
| Missing cells before cleaning | {missing} |
| Train / validation / test | {len(Xtr)} / {len(Xv)} / {len(Xte)} |

See figures/target_distribution.png and figures/correlation_matrix.png.

## 5. Methodology
### 5.1 Learning setting
Supervised regression. Compared a mean baseline, linear regression, Ridge, Random Forest and histogram gradient boosting. Added water-to-cement ratio and log(1 + age). Median imputation is performed in pipelines; linear models also standardize features.

### 5.2 Data split approach
Seeded 70/15/15 split (seed {SEED}). Hyperparameter search and shuffled 3-fold CV use training data only. Validation RMSE selects the model. The test split is held out until final evaluation. Duplicate records are removed before splitting.

### 5.3 Parameter settings
Exact selected settings are in outputs/hyperparameters.json.

## 6. Results and Analysis
### 6.1 Results
All models use the same held-out test examples.

| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---:|---:|---:|
{rows_md}

The selected model's RMSE is {(1-best.RMSE_MPa/baseline.RMSE_MPa)*100:.1f}% lower than the mean baseline (positive means improvement).

### 6.2 Analysis
Validation selected **{winner}**. Use figures/actual_vs_predicted.png and figures/residuals.png to inspect fit and error patterns. Permutation importance is available in outputs/permutation_importance.csv; it is a model-specific predictive diagnostic, not causal evidence. Errors may reflect nonlinear interactions and unobserved material or curing conditions. This benchmark does not guarantee performance at other plants or under different materials. Predictions must not replace laboratory testing or engineering standards.

## 7. Conclusion
The experiment compares five regression approaches using a reproducible split and a common held-out test set. The validation-selected model and its actual test metrics are reported above. Future work could evaluate uncertainty intervals and external datasets.

## References
[1] I.-C. Yeh, “Modeling of strength of high-performance concrete using artificial neural networks,” Cement and Concrete Research, 28(12), 1797–1808, 1998. UCI dataset record: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength .
[2] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” JMLR, 12, 2825–2830, 2011.
[3] UCI Machine Learning Repository, ucimlrepo: https://github.com/uci-ml-repo/ucimlrepo .

## AI Use Disclosure
Generative AI (ChatGPT, OpenAI) assisted with planning, code drafting and report organisation. The student must execute the code, inspect outputs, verify the analysis, edit the report and follow the course AI-use policy. Do not claim independent verification unless completed.
"""
    (OUT/"report_results.md").write_text(report,encoding="utf-8")
    print("\nSelected model:",winner,"\n",test.to_string(index=False))
    print("All outputs saved to",OUT)
if __name__=="__main__": main()
