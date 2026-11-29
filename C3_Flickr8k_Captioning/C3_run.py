"""C3 Flickr8k CNN-LSTM captioning. Expects Flickr8k images and captions CSV/text file in data/."""
from pathlib import Path
import re,json,random,time
from collections import Counter
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import models,transforms
from PIL import Image
from nltk.translate.bleu_score import corpus_bleu,SmoothingFunction
from transformers import BlipProcessor,BlipForConditionalGeneration
SEED=42;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent;D=ROOT/"data";O=ROOT/"outputs";F=ROOT/"figures";O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
# Use the public Flickr8k CC0 repack with explicit 6k/1k/1k image splits.
# Each record includes a decoded image and five human reference captions.
from datasets import load_dataset
hf=load_dataset("intro/flickr8k")
imgdir=D/"hf_images";imgdir.mkdir(parents=True,exist_ok=True)
pairs={};split_ids={"train":[],"dev":[],"test":[]}
SPLIT_LIMITS={"train":1000,"dev":200,"test":200}
for split in ("train","dev","test"):
 for i,row in enumerate(hf[split].select(range(min(SPLIT_LIMITS[split],len(hf[split]))))):
  name=row.get("file_name") or f"{split}_{i:05d}.jpg"
  if not name.lower().endswith((".jpg",".jpeg")):name += ".jpg"
  image=row["image"].convert("RGB")
  dest=imgdir/name
  if not dest.exists():image.save(dest,quality=95)
  caps=[row[f"caption_{j}"] for j in range(5) if row.get(f"caption_{j}")]
  caps=[" ".join(re.sub(r"[^a-zA-Z ]"," ",x.lower()).split()) for x in caps]
  caps=[x for x in caps if x]
  if caps:
   pairs[name]=caps;split_ids[split].append(name)
train_ids=split_ids["train"];val_ids=split_ids["dev"];test_ids=split_ids["test"]
if (len(train_ids),len(val_ids),len(test_ids)) != (1000,200,200):
 raise RuntimeError(f"Unexpected sampled split counts: {len(train_ids)}, {len(val_ids)}, {len(test_ids)}")
(O/"dataset_statistics.json").write_text(json.dumps({"source":"intro/flickr8k (Hugging Face; CC0-1.0 repack)","train_images":len(train_ids),"validation_images":len(val_ids),"test_images":len(test_ids),"sampling_note":"Deterministic first-N subset of the official Flickr8k train/dev/test partitions for feasible CPU execution (1000/200/200 images).","captions_per_image":5,"total_captions":sum(map(len,pairs.values()))},indent=2))
# Caption length EDA from training captions only.
train_lengths=[len(c.split()) for k in train_ids for c in pairs[k]]
pd.DataFrame({"caption_words":train_lengths}).describe().to_csv(O/"caption_length_statistics.csv")
fig,ax=plt.subplots(figsize=(6,4));ax.hist(train_lengths,bins=30);ax.set(xlabel="Caption length (words)",ylabel="Frequency",title="Flickr8k training caption lengths");fig.tight_layout();fig.savefig(F/"caption_length_distribution.png",dpi=160);plt.close(fig)
freq=Counter(w for i in train_ids for c in pairs[i] for w in c.split());vocab={"<pad>":0,"<start>":1,"<end>":2,"<unk>":3}
for w,n in freq.items():
 if n>=5:vocab[w]=len(vocab)
iv={v:k for k,v in vocab.items()};V=len(vocab);MAXLEN=30
device="cuda" if torch.cuda.is_available() else "cpu"
tfm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
cnn=models.resnet50(weights=models.ResNet50_Weights.DEFAULT);encoder=nn.Sequential(*list(cnn.children())[:-1]).to(device).eval()
for p in encoder.parameters():p.requires_grad=False
# Extract each image feature exactly once; five captions share the cached vector.
cache_path=O/"resnet50_features.npy"
cache_keys=sorted(pairs)
if cache_path.exists() and (O/"feature_keys.json").exists() and json.loads((O/"feature_keys.json").read_text())==cache_keys:
 feat_cache=torch.from_numpy(np.load(cache_path)).float()
else:
 feats=[]
 batch=[]
 for idx,k in enumerate(cache_keys):
  batch.append(tfm(Image.open(imgdir/k).convert("RGB")))
  if len(batch)==32 or idx==len(cache_keys)-1:
   with torch.no_grad():
    z=encoder(torch.stack(batch).to(device)).flatten(1).cpu()
   feats.append(z);batch=[]
 feat_cache=torch.cat(feats,dim=0)
 np.save(cache_path,feat_cache.numpy())
 (O/"feature_keys.json").write_text(json.dumps(cache_keys))
feature_index={k:i for i,k in enumerate(cache_keys)}
class CapData(Dataset):
 def __init__(self,keys):self.items=[(k,c) for k in keys for c in pairs[k]]
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  k,c=self.items[i]
  ids=[1]+[vocab.get(w,3) for w in c.split()[:MAXLEN-2]]+[2]
  ids=ids+[0]*(MAXLEN-len(ids))
  return feat_cache[feature_index[k]],torch.tensor(ids)
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(V,256,padding_idx=0);self.init=nn.Linear(2048,512);self.lstm=nn.LSTM(256,512,batch_first=True);self.fc=nn.Linear(512,V)
 def forward(self,feat,seq):
  h=torch.tanh(self.init(feat)).unsqueeze(0);c=torch.zeros_like(h);x=self.emb(seq[:,:-1]);z,_=self.lstm(x,(h,c));return self.fc(z)
model=Decoder().to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.CrossEntropyLoss(ignore_index=0)
train_loader=DataLoader(CapData(train_ids),batch_size=32,shuffle=True,num_workers=0)
val_loader=DataLoader(CapData(val_ids),batch_size=32,shuffle=False,num_workers=0)
history=[];val_history=[];best_val=float("inf");start=time.time()
for epoch in range(2):
 model.train();losses=[]
 for feat,seq in train_loader:
  feat,seq=feat.to(device),seq.to(device);opt.zero_grad();logits=model(feat,seq)
  loss=lossfn(logits.reshape(-1,V),seq[:,1:].reshape(-1));loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(loss.item())
 model.eval();v_losses=[]
 with torch.no_grad():
  for feat,seq in val_loader:
   feat,seq=feat.to(device),seq.to(device);logits=model(feat,seq)
   v_losses.append(lossfn(logits.reshape(-1,V),seq[:,1:].reshape(-1)).item())
 train_loss=float(np.mean(losses));val_loss=float(np.mean(v_losses))
 history.append(train_loss);val_history.append(val_loss);print("epoch",epoch+1,"train",train_loss,"validation",val_loss)
 if val_loss<best_val:
  best_val=val_loss;torch.save(model.state_dict(),O/"cnn_lstm_decoder.pt")
(O/"training_history.json").write_text(json.dumps({"train_loss":history,"validation_loss":val_history,"best_validation_loss":best_val,"training_seconds":time.time()-start,"device":device,"split_images":{"train":len(train_ids),"validation":len(val_ids),"test":len(test_ids)}},indent=2))
model.load_state_dict(torch.load(O/"cnn_lstm_decoder.pt",map_location=device))
fig,ax=plt.subplots(figsize=(6,4));ax.plot(range(1,len(history)+1),history,label="Train");ax.plot(range(1,len(val_history)+1),val_history,label="Validation");ax.set(xlabel="Epoch",ylabel="Cross-entropy loss",title="CNN-LSTM training history");ax.legend();fig.tight_layout();fig.savefig(F/"training_loss.png",dpi=160);plt.close(fig)
model.eval()
def decode(image_id):
 feat=feat_cache[feature_index[image_id]].to(device)
 h=torch.tanh(model.init(feat)).unsqueeze(0);c=torch.zeros_like(h);word=1;out=[]
 for _ in range(MAXLEN):
  x=model.emb(torch.tensor([[word]],device=device));z,(h,c)=model.lstm(x,(h,c));word=int(model.fc(z[:,0]).argmax(-1))
  if word==2:break
  if word>3:out.append(iv.get(word,""))
 return " ".join(out)
model.eval();refs=[];hyps=[];examples=[]
for k in test_ids:
 refs.append([[w for w in c.split()] for c in pairs[k]])
 hyp=decode(k).split();hyps.append(hyp)
 if len(examples)<6:examples.append({"image":k,"references":pairs[k],"prediction":" ".join(hyp)})
smooth=SmoothingFunction().method1
bleu={f"BLEU_{n}":corpus_bleu(refs,hyps,weights=tuple([1/n]*n+[0]*(4-n)),smoothing_function=smooth) for n in range(1,5)}
( O/"test_metrics.json").write_text(json.dumps({"bleu":bleu,"distinct_words":len(set(w for h in hyps for w in h)),"examples":examples},indent=2))
print("CNN-LSTM",bleu)
# Transfer-learning comparison: pretrained BLIP evaluated on the same untouched test images.
processor=BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip=BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device).eval()
blip_hyps=[]
for i in range(0,len(test_ids),8):
 batch_ids=test_ids[i:i+8]
 ims=[Image.open(imgdir/k).convert("RGB") for k in batch_ids]
 inputs=processor(images=ims,return_tensors="pt").to(device)
 with torch.no_grad():
  generated=blip.generate(**inputs,max_new_tokens=30,num_beams=3)
 blip_hyps.extend([processor.decode(x,skip_special_tokens=True).lower().split() for x in generated])
blip_bleu={f"BLEU_{n}":corpus_bleu(refs,blip_hyps,weights=tuple([1/n]*n+[0]*(4-n)),smoothing_function=smooth) for n in range(1,5)}
(O/"model_comparison.json").write_text(json.dumps({"cnn_lstm":bleu,"pretrained_blip":blip_bleu,"test_images":len(test_ids),"metric_note":"NLTK corpus BLEU with smoothing method1; both systems use identical Flickr8k test split and five references."},indent=2))
print("Pretrained BLIP",blip_bleu)
