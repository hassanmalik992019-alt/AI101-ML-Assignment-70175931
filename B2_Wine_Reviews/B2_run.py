"""B2 wine score regression; place winemag-data-130k-v2.csv in data/."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
SEED=42;ROOT=Path(__file__).resolve().parent;D=ROOT/"data";O=ROOT/"outputs";F=ROOT/"figures";O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
paths=list(D.glob("*.csv"))
if not paths: raise FileNotFoundError("Download zynicide/wine-reviews winemag-data-130k-v2.csv into data/.")
df=pd.read_csv(paths[0]);df=df.drop_duplicates().reset_index(drop=True)
if "points" not in df or "description" not in df: raise ValueError(f"Unexpected schema: {list(df.columns)}")
y=df.points.astype(float); text=df.description.fillna("").astype(str)
cat=[c for c in ["country","province","variety","winery","taster_name"] if c in df]
num=[c for c in ["price"] if c in df]
X=df[cat+num].copy();X["__text__"]=text
tr,tmp,ytr,ytmp=train_test_split(X,y,test_size=.20,random_state=SEED)
va,te,yv,yte=train_test_split(tmp,ytmp,test_size=.50,random_state=SEED)
def features(mode):
 parts=[]
 if mode in ("metadata","combined"):
  if num: parts.append(("num",Pipeline([("imp",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),num))
  if cat: parts.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",min_frequency=10))]),cat))
 if mode in ("text","combined"):parts.append(("text",TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=3),"__text__"))
 return ColumnTransformer(parts)
rows=[]
for mode in ["metadata","text","combined"]:
 for name,est in [("Ridge",Ridge(alpha=10)),("LinearSVR",__import__("sklearn.svm",fromlist=["LinearSVR"]).LinearSVR(C=.5,max_iter=5000))]:
  p=Pipeline([("features",features(mode)),("model",est)]);p.fit(tr,ytr);pred=p.predict(te)
  rows.append({"features":mode,"model":name,"MAE":mean_absolute_error(yte,pred),"RMSE":mean_squared_error(yte,pred)**.5,"R2":r2_score(yte,pred)})
base=DummyRegressor(strategy="mean").fit(np.zeros((len(ytr),1)),ytr);bp=base.predict(np.zeros((len(yte),1)))
rows.append({"features":"baseline","model":"Mean","MAE":mean_absolute_error(yte,bp),"RMSE":mean_squared_error(yte,bp)**.5,"R2":r2_score(yte,bp)})
res=pd.DataFrame(rows);res.to_csv(O/"ablation_model_comparison.csv",index=False)
bestrow=res[res.features!="baseline"].sort_values("RMSE").iloc[0];metrics=bestrow.to_dict();(O/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
# Residual analysis using selected feature/model pair.
mode=bestrow.features;est=Ridge(alpha=10) if bestrow.model=="Ridge" else __import__("sklearn.svm",fromlist=["LinearSVR"]).LinearSVR(C=.5,max_iter=5000)
p=Pipeline([("features",features(mode)),("model",est)]).fit(tr,ytr);pred=p.predict(te)
fig,ax=plt.subplots(figsize=(6,5));ax.scatter(pred,yte-pred,alpha=.35);ax.axhline(0,ls="--");ax.set(xlabel="Predicted points",ylabel="Residual",title="Wine score residuals");fig.tight_layout();fig.savefig(F/"residuals.png",dpi=160);plt.close(fig)
print(res.to_string(index=False));print(metrics)
