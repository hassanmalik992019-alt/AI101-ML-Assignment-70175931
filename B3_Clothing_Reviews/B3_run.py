"""B3 clothing review ratings; downloads the public CC0 dataset automatically."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,confusion_matrix
SEED=42;ROOT=Path(__file__).resolve().parent;D=ROOT/"data";O=ROOT/"outputs";F=ROOT/"figures";O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
# Public CC0-1.0 repack of the original Kaggle dataset; no Kaggle credentials required.
from datasets import load_dataset
raw=load_dataset("chibifire/kaggle-womens-ecom-clothing-reviews",split="train")
df=raw.to_pandas().rename(columns={"review_text":"Review Text","title":"Title","rating":"Rating","clothing_id":"Clothing ID","age":"Age","positive_feedback_count":"Positive Feedback Count","division_name":"Division Name","department_name":"Department Name","class_name":"Class Name","recommended_ind":"Recommended IND"})
df=df.dropna(subset=["Review Text"]).copy()
(O/"dataset_statistics.json").write_text(json.dumps({"source":"chibifire/kaggle-womens-ecom-clothing-reviews (CC0-1.0)","rows_after_drop_missing_review":int(len(df)),"columns":list(df.columns),"rating_distribution":{str(k):int(v) for k,v in df["Rating"].value_counts().sort_index().items()},"missing_values":{str(k):int(v) for k,v in df.isna().sum().items()}},indent=2))
dist=df["Rating"].value_counts().sort_index()
pd.DataFrame({"rating":dist.index,"count":dist.values}).to_csv(O/"rating_distribution.csv",index=False)
df["review_word_count"]=df["Review Text"].astype(str).str.split().str.len()
( O/"text_statistics.json").write_text(json.dumps({"review_word_count_mean":float(df.review_word_count.mean()),"review_word_count_median":float(df.review_word_count.median()),"review_word_count_p95":float(df.review_word_count.quantile(.95))},indent=2))
fig,ax=plt.subplots(figsize=(6,4));ax.bar(dist.index.astype(str),dist.values);ax.set(xlabel="Star rating",ylabel="Number of reviews",title="Rating class distribution");fig.tight_layout();fig.savefig(F/"rating_distribution.png",dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4));ax.hist(df.review_word_count,bins=40);ax.set(xlabel="Review words",ylabel="Frequency",title="Review length distribution");fig.tight_layout();fig.savefig(F/"review_length_distribution.png",dpi=160);plt.close(fig)
df["__text__"]=(df.get("Title",pd.Series("",index=df.index)).fillna("").astype(str)+" "+df["Review Text"].fillna("").astype(str)).str.strip()
y=df["Rating"].astype(int); forbidden=["Recommended IND","Rating","Review Text","Title","__text__","Unnamed: 0","row_id"]
X=df.drop(columns=forbidden,errors="ignore")
if "Positive Feedback Count" in X:X["Positive Feedback Count"]=np.log1p(X["Positive Feedback Count"].fillna(0))
X["__text__"]=df["__text__"]
cat=[c for c in X.select_dtypes(include=["object","category"]).columns if c!="__text__"];num=[c for c in X.columns if c not in cat+["__text__"]]
tr,tmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
va,te,yv,yte=train_test_split(tmp,ytmp,test_size=.50,random_state=SEED,stratify=ytmp)
def prep(mode):
 parts=[]
 if mode in ("structured","combined"):
  if num:parts.append(("num",Pipeline([("imp",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler(with_mean=False))]),num))
  if cat:parts.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",min_frequency=5))]),cat))
 if mode in ("text","combined"):parts.append(("text",TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2),"__text__"))
 return ColumnTransformer(parts)
rows=[]
for mode in ["structured","text","combined"]:
 for name,est in [("LogisticRegression",LogisticRegression(max_iter=2500,class_weight="balanced")),("LinearSVC",LinearSVC(class_weight="balanced"))]:
  p=Pipeline([("features",prep(mode)),("model",est)]);p.fit(tr,ytr);predv=p.predict(va)
  rows.append({"features":mode,"model":name,"val_accuracy":accuracy_score(yv,predv),"val_macro_f1":f1_score(yv,predv,average="macro"),"val_weighted_f1":f1_score(yv,predv,average="weighted"),"val_ordinal_mae":mean_absolute_error(yv,predv)})
res=pd.DataFrame(rows).sort_values("val_macro_f1",ascending=False);res.to_csv(O/"validation_model_comparison.csv",index=False)
bestrow=res.iloc[0]
est=LogisticRegression(max_iter=2500,class_weight="balanced") if bestrow.model=="LogisticRegression" else LinearSVC(class_weight="balanced")
# Refit once on train+validation; the held-out test split is used only for final evaluation.
Xfit=pd.concat([tr,va]);yfit=pd.concat([ytr,yv])
p=Pipeline([("features",prep(bestrow.features)),("model",est)]).fit(Xfit,yfit);pred=p.predict(te)
metrics={"features":bestrow.features,"model":bestrow.model,"validation_macro_f1":float(bestrow.val_macro_f1),
 "test_accuracy":accuracy_score(yte,pred),"test_macro_f1":f1_score(yte,pred,average="macro"),
 "test_weighted_f1":f1_score(yte,pred,average="weighted"),"test_ordinal_mae":mean_absolute_error(yte,pred),
 "train_size":int(len(tr)),"validation_size":int(len(va)),"test_size":int(len(te)),"seed":SEED,
 "confusion_matrix":confusion_matrix(yte,pred,labels=[1,2,3,4,5]).tolist()}
( O/"final_metrics.json").write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(figsize=(6,5));ax.imshow(metrics["confusion_matrix"]);ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),xlabel="Predicted rating",ylabel="True rating",title="5-class confusion matrix");fig.tight_layout();fig.savefig(F/"confusion_matrix.png",dpi=160);plt.close(fig)
print(res.to_string(index=False));print(json.dumps(metrics,indent=2))
