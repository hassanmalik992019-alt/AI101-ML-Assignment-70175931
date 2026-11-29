"""C1 English-to-Urdu: train GRU-attention seq2seq and evaluate pretrained MarianMT."""
from pathlib import Path
import re,json,random,time
from collections import Counter
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from datasets import load_dataset
from transformers import MarianMTModel,MarianTokenizer
from sacrebleu.metrics import BLEU,CHRF
SEED=42;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent;O=ROOT/"outputs";O.mkdir(exist_ok=True)
raw=load_dataset("Helsinki-NLP/opus-100","en-ur")
def get(ex):
 return ex["translation"]["en"].strip(),ex["translation"]["ur"].strip()
def valid(pair):
 en,ur=pair
 a=en.split();b=ur.split()
 return bool(a and b and len(a)<=30 and len(b)<=30 and max(len(a),len(b))/max(1,min(len(a),len(b)))<=3 and re.search(r"[\u0600-\u06FF]",ur))
trainpairs=[get(x) for x in raw["train"]]
before=len(trainpairs);seen=set();clean=[]
for p in trainpairs:
 key=(p[0].lower(),p[1])
 if key not in seen and valid(p):seen.add(key);clean.append(p)
trainpairs=clean[:50000]
valpairs=[get(x) for x in raw["validation"] if valid(get(x))][:2000]
testpairs=[get(x) for x in raw["test"] if valid(get(x))][:2000]
(O/"filter_counts.json").write_text(json.dumps({"train_before":before,"train_after_clean":len(clean),"train_used":len(trainpairs),"validation_used":len(valpairs),"test_used":len(testpairs)},indent=2))
counter=Counter(w for en,ur in trainpairs for w in ("<s> "+en.lower()+" </s> "+ur+" </s>").split())
vocab={"<pad>":0,"<unk>":1,"<s>":2,"</s>":3}
for w,n in counter.most_common(12000):
 if w not in vocab:vocab[w]=len(vocab)
iv={v:k for k,v in vocab.items()};V=len(vocab);MAX=32
def enc(s):return [2]+[vocab.get(w,1) for w in s.lower().split()[:MAX-2]]+[3]
class Pairs(Dataset):
 def __init__(self,pairs):self.pairs=pairs
 def __len__(self):return len(self.pairs)
 def __getitem__(self,i):return torch.tensor(enc(self.pairs[i][0])),torch.tensor(enc(self.pairs[i][1]))
def collate(batch):
 def pad(xs):
  out=torch.zeros(len(xs),MAX,dtype=torch.long)
  for i,x in enumerate(xs):out[i,:min(MAX,len(x))]=x[:MAX]
  return out
 return pad([x for x,y in batch]),pad([y for x,y in batch])
device="cuda" if torch.cuda.is_available() else "cpu"
tr=DataLoader(Pairs(trainpairs),batch_size=64,shuffle=True,collate_fn=collate)
va=DataLoader(Pairs(valpairs),batch_size=64,shuffle=False,collate_fn=collate)
class Encoder(nn.Module):
 def __init__(self):super().__init__();self.emb=nn.Embedding(V,256,padding_idx=0);self.rnn=nn.GRU(256,256,batch_first=True,bidirectional=True);self.bridge=nn.Linear(512,256)
 def forward(self,x):
  z,h=self.rnn(self.emb(x));return z,torch.tanh(self.bridge(torch.cat([h[-2],h[-1]],1))).unsqueeze(0)
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(V,256,padding_idx=0);self.att=nn.Linear(768,256);self.v=nn.Linear(256,1);self.rnn=nn.GRU(768,256,batch_first=True);self.out=nn.Linear(768,V)
 def step(self,word,h,enc,mask):
  q=h[-1].unsqueeze(1).expand(-1,enc.size(1),-1);e=self.v(torch.tanh(self.att(torch.cat([q,enc],-1)))).squeeze(-1);e=e.masked_fill(~mask,-1e9);a=e.softmax(-1);ctx=torch.bmm(a.unsqueeze(1),enc)
  z,h=self.rnn(torch.cat([self.emb(word),ctx],-1),h);return self.out(torch.cat([z,ctx],-1)),h,a
class Seq2Seq(nn.Module):
 def __init__(self):super().__init__();self.enc=Encoder();self.dec=Decoder()
 def forward(self,x,y,teacher=.5):
  enc,h=self.enc(x);mask=x.ne(0);word=y[:,0:1];outs=[]
  for t in range(1,y.size(1)):
   logits,h,_=self.dec.step(word,h,enc,mask);outs.append(logits);word=y[:,t:t+1] if random.random()<teacher else logits.argmax(-1)
  return torch.cat(outs,1)
model=Seq2Seq().to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.CrossEntropyLoss(ignore_index=0)
best=float("inf");history=[];start=time.time()
for ep in range(10):
 model.train();ls=[]
 for x,y in tr:
  x,y=x.to(device),y.to(device);opt.zero_grad();z=model(x,y);loss=lossfn(z.reshape(-1,V),y[:,1:].reshape(-1));loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();ls.append(loss.item())
 model.eval();vl=[]
 with torch.no_grad():
  for x,y in va:
   x,y=x.to(device),y.to(device);z=model(x,y,teacher=0);vl.append(lossfn(z.reshape(-1,V),y[:,1:].reshape(-1)).item())
 trainloss=float(np.mean(ls));valloss=float(np.mean(vl));history.append({"train":trainloss,"validation":valloss});print(ep+1,trainloss,valloss)
 if valloss<best:best=valloss;torch.save(model.state_dict(),O/"gru_attention.pt")
(O/"loss_history.json").write_text(json.dumps({"history":history,"seconds":time.time()-start,"device":device},indent=2))
model.load_state_dict(torch.load(O/"gru_attention.pt",map_location=device));model.eval()
def greedy(en):
 x=torch.tensor([enc(en)],device=device);encout,h=model.enc(x);mask=x.ne(0);word=torch.tensor([[2]],device=device);out=[]
 for _ in range(MAX):
  z,h,_=model.dec.step(word,h,encout,mask);idx=int(z.argmax(-1)[0,0])
  if idx==3:break
  out.append(iv.get(idx,"<unk>"));word=torch.tensor([[idx]],device=device)
 return " ".join(out)
refs=[];hyps=[];srcs=[]
for en,ur in testpairs:
 srcs.append(en);refs.append(ur);hyps.append(greedy(en))
bleu=BLEU().corpus_score(hyps,[refs]).score;chrf=CHRF().corpus_score(hyps,[refs]).score
(O/"gru_test_metrics.json").write_text(json.dumps({"sacrebleu":bleu,"chrf":chrf},indent=2))
# Evaluate pretrained model on the identical fixed test subset.
name="Helsinki-NLP/opus-mt-en-ur";tok=MarianTokenizer.from_pretrained(name);mt=MarianMTModel.from_pretrained(name).to(device)
outs=[]
for i in range(0,len(srcs),16):
 batch=tok(srcs[i:i+16],return_tensors="pt",padding=True,truncation=True,max_length=128).to(device)
 with torch.no_grad():gen=mt.generate(**batch,num_beams=4,max_length=128)
 outs.extend(tok.batch_decode(gen,skip_special_tokens=True))
pre={"sacrebleu":BLEU().corpus_score(outs,[refs]).score,"chrf":CHRF().corpus_score(outs,[refs]).score}
(O/"marian_test_metrics.json").write_text(json.dumps(pre,indent=2))
pd.DataFrame({"source":srcs[:10],"reference":refs[:10],"gru":hyps[:10],"marian":outs[:10]}).to_csv(O/"translation_examples.csv",index=False)
print("GRU",bleu,chrf,"Marian",pre)
