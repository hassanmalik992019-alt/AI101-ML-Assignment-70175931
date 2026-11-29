"""Build concise two-column A4 reports from completed experiment outputs only."""
from pathlib import Path
import json,sys,csv
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT=Path(__file__).resolve().parent
TASKS={
 "A2":("A2_Concrete_Strength","A2_Report.pdf","Concrete Compressive Strength"),
 "B3":("B3_Clothing_Reviews","B3_Report.pdf","Women's Clothing Review Rating"),
 "C3":("C3_Flickr8k_Captioning","C3_Report.pdf","Flickr8k Image Captioning"),
}
def readj(path):
 p=Path(path)
 if not p.exists():raise FileNotFoundError(f"Required real experiment output missing: {p}")
 return json.loads(p.read_text())
def fmt(x,n=3):
 try:return f"{float(x):.{n}f}"
 except:return str(x)
def esc(x):
 return str(x).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("_","\\_")
class TwoColumnDoc(BaseDocTemplate):
 def __init__(self,filename,**kw):
  super().__init__(filename,pagesize=A4,leftMargin=15*mm,rightMargin=15*mm,topMargin=15*mm,bottomMargin=15*mm,**kw)
  w,h=A4;gap=6*mm;col=(w-30*mm-gap)/2
  frames=[Frame(15*mm,15*mm,col,h-30*mm,id="left",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
          Frame(15*mm+col+gap,15*mm,col,h-30*mm,id="right",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
  self.addPageTemplates([PageTemplate(id="two-col",frames=frames,onPage=self.footer)])
 def footer(self,canvas,doc):
  canvas.saveState();canvas.setFont("Helvetica",8);canvas.drawCentredString(A4[0]/2,8*mm,f"70175931 | {doc.page}");canvas.restoreState()
def make(task):
 folder,pdfname,title=TASKS[task];base=ROOT/folder;out=base/"outputs";fig=base/"figures";report=base/"report"
 if task=="A2":
  m=readj(out/"final_metrics.json");stats=readj(out/"dataset_statistics.json");ab=readj(out/"feature_engineering_comparison.json")
  rows=list(csv.DictReader((out/"model_comparison.csv").open()))
  ds=f"UCI Concrete Compressive Strength (ID 165), {stats['n_samples']} rows and {stats['n_original_features']} original numeric input features. Target is compressive strength in MPa. Cleaning and engineered features are recorded in the experiment script; missing values: {sum(stats['missing_values'].values())}."
  method="A fixed 80/20 train/test split (seed 42) was used. Candidate regressors were linear regression, polynomial Ridge, Random Forest and HistGradientBoosting. Tuned models used five-fold shuffled training-only cross-validation with RMSE selection; the held-out test set was reserved for final assessment. Imputation and scaling were fitted inside pipelines."
  results=f"CV-selected model: {esc(m['selected_model'])}. Test MAE {fmt(m['test_mae'])} MPa, RMSE {fmt(m['test_rmse'])} MPa and R² {fmt(m['test_r2'])}. Feature engineering comparison: raw-feature RMSE {fmt(ab['raw_features_rmse'])} versus engineered-feature RMSE {fmt(ab['engineered_features_rmse'])}."
  tabledata=[["Model","CV RMSE","Test RMSE","Test R²"]]+[[r["model"],fmt(r["cv_rmse_mean"]),fmt(r["test_rmse"]),fmt(r["test_r2"])] for r in rows]
  imgs=["target_relationships.png","predicted_vs_actual.png","residuals.png"]
  statsline=f"Train {m['train_size']}; test {m['test_size']}; target range {fmt(stats['target_min'])}–{fmt(stats['target_max'])} MPa; median {fmt(stats['target_median'])} MPa."
  refs="UCI Machine Learning Repository, Concrete Compressive Strength (ID 165); Yeh, I-C. (1998), Modeling of strength of high-performance concrete using artificial neural networks, Cement and Concrete Research 28(12), 1797–1808."
 elif task=="B3":
  m=readj(out/"final_metrics.json");stats=readj(out/"dataset_statistics.json");txt=readj(out/"text_statistics.json")
  rows=list(csv.DictReader((out/"validation_model_comparison.csv").open()))
  ds=f"Women's Clothing E-Commerce Reviews, upstream Kaggle dataset repacked on Hugging Face under CC0-1.0. {stats['rows_after_drop_missing_review']} rows remain after excluding missing review text. Target: ordinal 1–5 star Rating; nulls are handled within training pipelines."
  method="A stratified 70/15/15 train/validation/test split (seed 42) was used. Text TF–IDF word unigrams/bigrams were compared with structured metadata and their combination. Logistic Regression and class-weighted LinearSVC were compared. Model/feature selection used validation macro-F1; the selected pipeline was refit on train+validation and evaluated once on the held-out test set. Recommended IND was excluded to avoid outcome leakage."
  results=f"Selected {esc(m['features'])} features with {esc(m['model'])}. Held-out test accuracy {fmt(m['test_accuracy'])}, macro-F1 {fmt(m['test_macro_f1'])}, weighted-F1 {fmt(m['test_weighted_f1'])}, ordinal MAE {fmt(m['test_ordinal_mae'])}. Review word count mean {fmt(txt['review_word_count_mean'],1)}; median {fmt(txt['review_word_count_median'],1)}."
  tabledata=[["Features","Model","Val macro-F1"]]+[[r["features"],r["model"],fmt(r["val_macro_f1"])] for r in rows]
  imgs=["rating_distribution.png","review_length_distribution.png","confusion_matrix.png"]
  statsline=f"Train {m['train_size']}; validation {m['validation_size']}; test {m['test_size']}. Rating distribution and text-length summaries are saved in outputs."
  refs="nicapotato, Women's E-Commerce Clothing Reviews, Kaggle (23,486 reviews; CC0-1.0); public repack: chibifire/kaggle-womens-ecom-clothing-reviews."
 elif task=="C3":
  stats=readj(out/"dataset_statistics.json");hist=readj(out/"training_history.json");m=readj(out/"model_comparison.json")
  rows=[["System","BLEU-1","BLEU-2","BLEU-3","BLEU-4"]]
  for name,d in [("CNN-LSTM",m["cnn_lstm"]),("Pretrained BLIP",m["pretrained_blip"])]:
   rows.append([name]+[fmt(d[f"BLEU_{n}"],4) for n in range(1,5)])
  ds=f"Flickr8k CC0-1.0 repack: {stats['train_images']} train, {stats['validation_images']} development and {stats['test_images']} test images, each with five reference captions."
  method=f"A frozen ImageNet-pretrained ResNet50 extracts image features once per image; a trained LSTM decoder learns captions for ten epochs. A pretrained Salesforce BLIP base model is evaluated on the identical untouched test split. Device: {hist['device']}; training time {fmt(hist['training_seconds'],1)} seconds. Captions are lowercased and punctuation-normalized; vocabulary words occurring fewer than five times map to UNK."
  results="Both systems are evaluated against the five human references per image with smoothed corpus BLEU-1 through BLEU-4. These metrics are task-specific and should not be compared directly with scores produced by other tokenizers or evaluation pipelines."
  imgs=["caption_length_distribution.png","training_loss.png"]
  statsline=f"Total images {stats['train_images']+stats['validation_images']+stats['test_images']}; training captions {stats['total_captions']}; train loss last epoch {fmt(hist['train_loss'][-1])}."
  refs="Hodosh, M., Young, P. and Hockenmaier, J. (2013), Framing Image Description as a Ranking Task, Journal of Artificial Intelligence Research 47, 853–899; Flickr8k CC0-1.0 repack, intro/flickr8k."
 else:raise ValueError(task)
 styles=getSampleStyleSheet()
 styles.add(ParagraphStyle(name="Body2",parent=styles["BodyText"],fontName="Helvetica",fontSize=9.3,leading=11.2,spaceAfter=3))
 styles.add(ParagraphStyle(name="Head2",parent=styles["Heading2"],fontName="Helvetica-Bold",fontSize=10.5,leading=12,spaceBefore=4,spaceAfter=2))
 styles.add(ParagraphStyle(name="Title2",parent=styles["Title"],fontName="Helvetica-Bold",fontSize=14,leading=16,alignment=TA_CENTER,spaceAfter=4))
 story=[Paragraph(esc(title),styles["Title2"]),Paragraph("Hassan Malik | Roll 70175931 | BSES Section C | The University of Lahore",styles["Body2"])]
 def sec(h,t):story.extend([Paragraph(esc(h),styles["Head2"]),Paragraph(t,styles["Body2"])])
 sec("1. Introduction","This study applies machine learning to "+esc(title.lower())+". The objective is to compare reproducible baselines and report held-out performance without using test data for model selection.")
 sec("2. Problem Statement",{"A2":"Predict continuous concrete compressive strength from mixture composition and curing age; errors are measured in MPa.","B3":"Classify customer clothing reviews into one of five ordinal star ratings from review text and permitted product/reviewer metadata.","C3":"Generate an English natural-language caption for an image and compare a trained CNN–LSTM decoder with a pretrained vision-language model."}[task])
 sec("3. Dataset Used",esc(ds))
 sec("4. Dataset Statistics",esc(statsline))
 if task=="A2":
  sec("5. Methodology",esc(method))
 elif task=="B3":
  sec("5. Methodology",esc(method))
 else:sec("5. Methodology",esc(method))
 sec("6. Results and Analysis",esc(results))
 t=Table(tabledata,repeatRows=1,colWidths=[col for col in [None]*len(tabledata[0])])
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8edf3")),("GRID",(0,0),(-1,-1),.35,colors.grey),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7.5),("LEADING",(0,0),(-1,-1),9),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]))
 story.extend([Spacer(1,3),t,Spacer(1,4)])
 for name in imgs:
  p=fig/name
  if p.exists():
   im=Image(str(p));im._restrictSize(245,105);story.append(im);story.append(Spacer(1,3))
 sec("7. Conclusion",{"A2":"The selected model's held-out metrics quantify prediction accuracy on the fixed test split. The residual and feature-ablation outputs should be used to discuss generalization and the contribution of engineered inputs.","B3":"The validation-selected classifier was evaluated on a separate test set. Macro-F1 and ordinal MAE jointly describe class balance and rating-distance errors; confusion-matrix patterns identify common rating confusions.","C3":"The comparison measures caption overlap against multiple human references. BLEU does not fully capture semantic correctness, so example captions and qualitative error inspection remain important."}[task])
 sec("AI Use Disclosure","ChatGPT assisted with code drafting, experiment workflow and report generation. Metrics and plots in this document are read from the task's executed output files. The student must review the code, verify the results and be prepared to explain the methodology; this report does not claim independent student verification.")
 sec("References",esc(refs))
 dest=report/("70175931_"+task+"_Report.pdf");dest.parent.mkdir(parents=True,exist_ok=True)
 doc=TwoColumnDoc(str(dest));doc.build(story)
 if doc.page>2:raise RuntimeError(f'Report exceeds two pages: {doc.page}')
 print(dest)
if __name__=="__main__":
 if len(sys.argv)!=2 or sys.argv[1] not in TASKS:raise SystemExit("Usage: python build_reports.py A2|B3|C3")
 make(sys.argv[1])
