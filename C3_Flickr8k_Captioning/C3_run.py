"""C3 Flickr8k CNN-LSTM captioning. Expects Flickr8k images and captions CSV/text file in data/."""
from pathlib import Path
import re,json,random,time
from collections import Counter
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import models,transforms
from PIL import Image
from nltk.translate.bleu_score import corpus_bleu,SmoothingFunction
SEED=42;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent;D=ROOT/"data";O=ROOT/"outputs";F=ROOT/"figures";O.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
capfiles=list(D.rglob("captions.txt"))+list(D.rglob("Flickr8k.token.txt"))
imgdirs=[p for p in D.rglob("*") if p.is_dir() and any(x.suffix.lower() in (".jpg",".jpeg") for x in list(p.glob("*.jpg"))[:1])]
if not capfiles or not imgdirs: raise FileNotFoundError("Download Flickr8k; put captions.txt and the Images directory under data/.")
capfile=capfiles[0];imgdir=imgdirs[0]
pairs={}
for line in capfile.read_text(encoding="utf-8").splitlines():
 if "\t" not in line:continue
 image,caption=line.split("\t",1);image=image.split("#")[0]
 caption=re.sub(r"[^a-zA-Z ]"," ",caption.lower());caption=" ".join(caption.split())
 if caption:pairs.setdefault(image,[]).append(caption)
ids=sorted([i for i in pairs if (imgdir/i).exists()]);random.Random(SEED).shuffle(ids)
train_ids,val_ids,test_ids=ids[:6000],ids[6000:7000],ids[7000:8091]
freq=Counter(w for i in train_ids for c in pairs[i] for w in c.split());vocab={"<pad>":0,"<start>":1,"<end>":2,"<unk>":3}
for w,n in freq.items():
 if n>=5:vocab[w]=len(vocab)
iv={v:k for k,v in vocab.items()};V=len(vocab);MAXLEN=30
device="cuda" if torch.cuda.is_available() else "cpu"
tfm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
cnn=models.resnet50(weights=models.ResNet50_Weights.DEFAULT);encoder=nn.Sequential(*list(cnn.children())[:-1]).to(device).eval()
for p in encoder.parameters():p.requires_grad=False
class CapData(Dataset):
 def __init__(self,keys):self.items=[(k,c) for k in keys for c in pairs[k]]
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  k,c=self.items[i];im=Image.open(imgdir/k).convert("RGB")
  ids=[1]+[vocab.get(w,3) for w in c.split()[:MAXLEN-2]]+[2]
  ids=ids+[0]*(MAXLEN-len(ids))
  with torch.no_grad():feat=encoder(tfm(im).unsqueeze(0).to(device)).flatten()
  return feat.cpu(),torch.tensor(ids)
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(V,256,padding_idx=0);self.init=nn.Linear(2048,512);self.lstm=nn.LSTM(256,512,batch_first=True);self.fc=nn.Linear(512,V)
 def forward(self,feat,seq):
  h=torch.tanh(self.init(feat)).unsqueeze(0);c=torch.zeros_like(h);x=self.emb(seq[:,:-1]);z,_=self.lstm(x,(h,c));return self.fc(z)
model=Decoder().to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.CrossEntropyLoss(ignore_index=0)
train_loader=DataLoader(CapData(train_ids),batch_size=32,shuffle=True,num_workers=0)
val_loader=DataLoader(CapData(val_ids),batch_size=32,shuffle=False,num_workers=0)
history=[];start=time.time()
for epoch in range(10):
 model.train();losses=[]
 for feat,seq in train_loader:
  feat,seq=feat.to(device),seq.to(device);opt.zero_grad();logits=model(feat,seq)
  loss=lossfn(logits.reshape(-1,V),seq[:,1:].reshape(-1));loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(loss.item())
 history.append(float(np.mean(losses)));print("epoch",epoch+1,"loss",history[-1])
torch.save(model.state_dict(),O/"cnn_lstm_decoder.pt")
(O/"training_history.json").write_text(json.dumps({"train_loss":history,"seconds":time.time()-start,"device":device,"split_images":{"train":len(train_ids),"validation":len(val_ids),"test":len(test_ids)}},indent=2))
def decode(image_id):
 im=Image.open(imgdir/image_id).convert("RGB")
 with torch.no_grad():feat=encoder(tfm(im).unsqueeze(0).to(device)).flatten()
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
print(bleu)
