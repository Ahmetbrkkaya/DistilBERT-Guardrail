"""Ağırlıkları yerel diskten yükler. İnternet bağlantısına ihtiyaç duymaz."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import time
from pathlib import Path
import torch
from torch import nn
from transformers import DistilBertModel, DistilBertConfig, DistilBertTokenizerFast
from safetensors.torch import load_file
from egitim import Guard, TASKS, LIMIT

def locate(root):
    candidates=[(root/"model",root/"model"/"guard_42.safetensors"),
                (root/".konu12_cache",root/"egitim_kayitlari"/"guard_42.safetensors")]
    for path,weights in candidates:
        if (path/"config.json").is_file() and (path/"tokenizer.json").is_file() and weights.is_file():
            return path,weights
    raise FileNotFoundError("Konu12_Model_42.zip içindeki model klasörünü app.py ile aynı dizine çıkar.")

class DemoGuard(Guard):
    def __init__(self,path):
        nn.Module.__init__(self)
        cfg=DistilBertConfig.from_json_file(str(path/"config.json"))
        cfg._attn_implementation = "sdpa"
        self.encoder=DistilBertModel(cfg)
        self.drop=nn.Dropout(0.15)
        self.heads=nn.Linear(cfg.dim,2)

def open_model(root):
    directory,weights=locate(Path(root))
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    tk=DistilBertTokenizerFast.from_pretrained(str(directory),local_files_only=True)
    model=DemoGuard(directory)
    model.load_state_dict(load_file(str(weights),device="cpu"),strict=True)
    return tk,model.eval()

@torch.inference_mode()
def scan(tk,model,text,task):
    text=text.strip()
    if not text:
        raise ValueError("Lütfen İngilizce bir metin gir.")
    idx=TASKS.index(task)
    started=time.perf_counter()
    tokens=tk(text,truncation=False,return_attention_mask=False,verbose=False)["input_ids"]
    ids=tokens if len(tokens)<=LIMIT else tokens[:LIMIT-1]+[tokens[-1]]
    x=torch.tensor([ids],dtype=torch.long)
    logit=model(x,torch.ones_like(x),torch.tensor([idx]))
    prob=torch.sigmoid(logit).item()
    return dict(score=prob,ms=(time.perf_counter()-started)*1000,length=len(tokens),used=len(ids))
