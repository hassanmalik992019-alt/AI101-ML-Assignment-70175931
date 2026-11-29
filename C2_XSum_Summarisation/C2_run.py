"""C2 XSum: Lead-1 baseline and fine-tuned T5-small. Requires GPU for practical training."""
from pathlib import Path
import json,random,time
import numpy as np,pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,DataCollatorForSeq2Seq,Seq2SeqTrainingArguments,Seq2SeqTrainer
import evaluate
SEED=42; random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent;O=ROOT/"outputs";F=ROOT/"figures";O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
ds=load_dataset("EdinburghNLP/xsum")
train=ds["train"].shuffle(seed=SEED).select(range(20000))
val=ds["validation"].shuffle(seed=SEED).select(range(1000))
test=ds["test"].shuffle(seed=SEED).select(range(1000))
def stats(rows):
 a=[len(x.split()) for x in rows["document"]];s=[len(x.split()) for x in rows["summary"]]
 novel=[]
 for d,sm in zip(rows["document"],rows["summary"]):
  db=set(zip(d.lower().split(),d.lower().split()[1:]));sb=list(zip(sm.lower().split(),sm.lower().split()[1:]))
  novel.append(sum(x not in db for x in sb)/max(1,len(sb)))
 return {"article_mean":float(np.mean(a)),"article_median":float(np.median(a)),"article_p95":float(np.percentile(a,95)),"summary_mean":float(np.mean(s)),"summary_median":float(np.median(s)),"summary_p95":float(np.percentile(s,95)),"compression_mean":float(np.mean(np.array(s)/np.maximum(a,1))),"novel_bigram_fraction":float(np.mean(novel))}
(O/"dataset_statistics.json").write_text(json.dumps(stats(train),indent=2))
rouge=evaluate.load("rouge")
def lead1(doc):
 # First sentence approximation, report this sentence-boundary heuristic.
 import re
 return re.split(r'(?<=[.!?])\s+',doc.strip())[0]
baseline=[lead1(x) for x in test["document"]]
base=rouge.compute(predictions=baseline,references=test["summary"],use_stemmer=True)
(O/"lead1_metrics.json").write_text(json.dumps(base,indent=2))
model_name="t5-small";tok=AutoTokenizer.from_pretrained(model_name);model=AutoModelForSeq2SeqLM.from_pretrained(model_name)
def prep(batch):
 inputs=["summarize: "+x for x in batch["document"]]
 enc=tok(inputs,max_length=512,truncation=True)
 labels=tok(text_target=batch["summary"],max_length=64,truncation=True)
 enc["labels"]=labels["input_ids"];return enc
cols=train.column_names
trt=train.map(prep,batched=True,remove_columns=cols);vat=val.map(prep,batched=True,remove_columns=val.column_names);tet=test.map(prep,batched=True,remove_columns=test.column_names)
args=Seq2SeqTrainingArguments(output_dir=str(ROOT/"checkpoints"/"t5-small"),evaluation_strategy="epoch",save_strategy="epoch",learning_rate=5e-5,per_device_train_batch_size=4,per_device_eval_batch_size=4,gradient_accumulation_steps=4,num_train_epochs=2,weight_decay=.01,predict_with_generate=True,generation_num_beams=4,generation_max_length=64,save_total_limit=2,load_best_model_at_end=True,fp16=torch.cuda.is_available(),logging_steps=100,report_to="none",seed=SEED)
trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=trt,eval_dataset=vat,tokenizer=tok,data_collator=DataCollatorForSeq2Seq(tok,model=model))
start=time.time();trainer.train();elapsed=time.time()-start
pred=trainer.predict(tet,max_length=64,num_beams=4,metric_key_prefix="test")
generated=tok.batch_decode(pred.predictions,skip_special_tokens=True)
metrics=rouge.compute(predictions=generated,references=test["summary"],use_stemmer=True)
metrics.update({"training_seconds":elapsed,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})
(O/"t5_metrics.json").write_text(json.dumps(metrics,indent=2))
pd.DataFrame({"article":test["document"][:5],"reference":test["summary"][:5],"lead1":baseline[:5],"t5":generated[:5]}).to_csv(O/"examples.csv",index=False)
print("Lead-1",base);print("T5",metrics)
