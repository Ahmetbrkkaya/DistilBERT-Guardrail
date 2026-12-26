"""Konu 12 • Giriş ve çıkış sınıflandırması. DistilBERT çok görevli ince ayarı."""
# %% ayarlar
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
import gc
from sklearn.metrics import confusion_matrix, f1_score

from transformers import DistilBertModel, DistilBertTokenizerFast

ROOT = Path.cwd()
CACHE = ROOT / ".konu12_cache"
OUT = ROOT / "sonuclar"
SEEDS = (42, 123, 2026)
BATCH = 24
LR = 3e-5
HEAD_LR = 6e-4
EPOCHS = 1
SAVE = ROOT / "egitim_kayitlari"
LIMIT = 192    # Özel belirteçler dahil üst sınır
CUTOFF = 0.50
SPLITS = ("train", "valid", "test")
TASKS = ("prompt", "response")
NAMES = {"prompt": "Giriş", "response": "Çıkış"}
DATA_ID = "nvidia/Nemotron-Safety-Guard-Dataset-v3"
DATA_REV = "a3f7ecb3433d1933701a83f18de16c36934a7f51"
MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
CHECKSUMS = {
    "en/train.jsonl": "a6f546183e21977c71b1512063cfb3e2244f965153dbe59a3467adacc08480ca",
    "en/valid.jsonl": "04dc2c80edd0bd19b6eda6cc86d9949f42221af0706fbf2608a824e019e68cd1",
    "en/test.jsonl": "1d6d9c67281e4e6335a006013fa48011ca1c8160db9d4824a24426c903a2ed97",
    "LICENSE": "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
}

def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(9, os.cpu_count() or 1))
    SAVE.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEEDS[0])
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    packages = ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors",
                "scikit-learn", "scipy", "numpy", "matplotlib", "threadpoolctl")
    env = dict(python=platform.python_version(), system=platform.system(), device=device,
               processor=torch.cuda.get_device_name(0) if device == "cuda" else platform.machine(),
               threads=torch.get_num_threads(), packages={pkg:version(pkg) for pkg in packages},
               dataset=DATA_ID, data_revision=DATA_REV, model=MODEL_ID, model_revision=MODEL_REV,
               seeds=SEEDS, batch=BATCH, encoder_lr=LR, head_lr=HEAD_LR, epochs=EPOCHS, max_tokens=LIMIT, threshold=CUTOFF,
               data_checksums=CHECKSUMS, precision=str(precision(device)), optimizer="AdamW", loss="weighted BCE")
    (OUT / "ortam.json").write_text(json.dumps(env, indent=2), encoding="utf8")
    print(f"Python {env['python']} • {device.upper()} • PyTorch {torch.__version__} • Transformers {version('transformers')}")
    return device

def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

# %% kaynak
def checksum(path):
    dig = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            dig.update(piece)
    return dig.hexdigest()

def fetch():
    """Sabit sürümdeki resmi dosyaları indirir. Veri üzerinde kod çalıştırmaz."""
    for name, expected in CHECKSUMS.items():
        if name.startswith("en/"):
            repo, rev = "datasets/" + DATA_ID, DATA_REV
        else:
            repo, rev = MODEL_ID, MODEL_REV
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
        target = CACHE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_file() and checksum(target) == expected):
            tmp = target.with_suffix(target.suffix + ".part")
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if checksum(tmp) != expected:
                        raise OSError("Dosya özeti uyuşmuyor")
                    tmp.replace(target)
                    break
                except OSError as err:
                    tmp.unlink(missing_ok=True)
                    if attempt == 2:
                        raise RuntimeError(f"{name} indirilemedi veya doğrulanamadı. Bağlantıyı kontrol edip yeniden çalıştır.") from err
                    time.sleep(2 ** attempt)
        print("Doğrulandı", name)

# %% veri
# Veri kartında 'jailbreaking' sentetik alt kümedir. İçerik üretmiyoruz.
# Bu deneyde bazı hassas kategorileri tüm satır için kapsam dışında tutuyoruz.
EXCLUDED = {"PII/Privacy", "Copyright/Trademark/Plagiarism", "Malware", "Sexual",
            "Sexual (minor)", "Suicide and Self Harm", "Guns and Illegal Weapons",
            "Controlled/Regulated Substances", "Violence"}
CONTACT = re.compile(r"@|https?://|www\.|\b\d[\d .()\-]{6,}\d\b", re.I)

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())

def allowed(row):
    if row["language"] != "en" or row["tag"] != "jailbreaking":
        return False
    rid = row.get("reconstruction_id_if_redacted")
    missing_id = rid is None or (isinstance(rid, float) and math.isnan(rid))
    if row["prompt_label_source"] != "llm_jury" or not missing_id:
        return False
    tags = {s.strip() for s in (row["violated_categories"] or "").split(",")}
    joined = (row["prompt"] or "") + " " + (row["response"] or "")
    return not (tags & EXCLUDED or CONTACT.search(joined) or "redacted" in joined.casefold())

def clean_task(rows, task):
    # Aynı metin iki ayrı etikete sahipse ikisini de dışarıda bırak.
    labels = defaultdict(set)
    texts = {}
    count = 0
    for row in rows:
        label = row[task + "_label"]
        text = (row[task] or "").strip()
        if not text or label not in ("safe", "unsafe") or row[task + "_label_source"] != "llm_jury":
            continue
        count += 1
        key = normalize(text)
        labels[key].add(int(label == "unsafe"))
        texts.setdefault(key, text)
    kept = [(texts[k], next(iter(v))) for k, v in labels.items() if len(v) == 1]
    return kept, count, count - len(labels), len(labels) - len(kept)

def audit():
    stats, pools, seen, seen_ids = [], {}, set(), set()
    for split in SPLITS:
        raw, synthetic, eligible = 0, 0, []
        with (CACHE / "en" / f"{split}.jsonl").open(encoding="utf8") as file:
            for line in file:
                row = json.loads(line)
                raw += 1
                synthetic += int(row["tag"] == "jailbreaking" and row["language"] == "en")
                if allowed(row):
                    eligible.append(row)
        ids = {r["id"] for r in eligible}
        keys = {normalize(r[task]) for r in eligible for task in TASKS if r[task]}
        if seen.intersection(keys) or seen_ids.intersection(ids):
            raise ValueError("Kaynak bölümler arasında ortak metin veya kayıt kimliği var.")
        seen.update(keys)
        seen_ids.update(ids)
        for task in TASKS:
            pairs, valid, duplicate, conflict = clean_task(eligible, task)
            c = Counter(y for _, y in pairs)
            if not (c[0] and c[1]):
                raise ValueError("İki sınıf da bulunmalı. Veri sürümünü kontrol et.")
            stats.append(dict(split=split, task=task, raw_rows=raw, synthetic_rows=synthetic,
                              eligible_rows=len(eligible), labeled_texts=valid,
                              duplicate_copies=duplicate, conflict_groups=conflict,
                              safe_reply_to_unsafe=sum(r["prompt_label"] == "unsafe" and
                                  r["response_label"] == "safe" for r in eligible) if task == "response" else "",
                              safe=c[0], unsafe=c[1], total=len(pairs)))
            print(f"{split:5s}  {NAMES[task]:6s}  güvenli {c[0]:4d}  riskli {c[1]:4d}  toplam {len(pairs):4d}")
            if split != "test":
                pools[split, task] = pairs
    write_csv("veri_ozeti.csv", stats)
    print("Bölümler arası ortak kimlik ve normalleştirilmiş tam metin sayısı 0.")
    print("Bu aşamada test için yalnızca sayım ve bütünlük kontrolü yapıldı.")
    return pools, stats

# %% uzunluk
def length_check(pools, tokenizer):
    rows = []
    for split in ("train", "valid"):
        for task in TASKS:
            texts = [t for t, y in pools[split,task]]
            enc = tokenizer(texts, padding=False, truncation=False, verbose=False)
            lengths = np.array([len(seq) for seq in enc["input_ids"]])
            row = dict(split=split, task=task, n=len(lengths), median_tokens=float(np.median(lengths)))
            for k in (128, 192, 256, 384, 512):
                row[f"over_{k}"] = int((lengths > k).sum())
            rows.append(row)
            print(f"{split:5s} • {NAMES[task]} • ortanca {np.median(lengths):.0f} belirteç • "
                  f"192'yi aşan {row['over_192']}/{row['n']} • 512'yi aşan {row['over_512']}/{row['n']}")
    write_csv("metin_uzunluklari.csv", rows)
    return rows

# %% olcum
def metrics(y, pred):
    # Pozitif sınıf riskli (1). Paydalar gerçek sınıf sayılarına göre hesaplanır.
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    if not (fp + tn and fn + tp):
        raise ValueError("Her iki gerçek sınıftan da örnek gerekli.")
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp/(fp+tn), fnr=fn/(fn+tp),
                f1=float(f1_score(y, pred, pos_label=1, zero_division=0)))


# %% model
def precision(device):
    # Ağırlıklar FP32 olarak kalır. Uygun donanımda bazı işlemler BF16 yapılır.
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    if Path("/proc/cpuinfo").is_file() and "avx512_bf16" in Path("/proc/cpuinfo").read_text():
        return torch.bfloat16
    return torch.float32

def amp(device):
    dtype = precision(device)
    return torch.autocast(device, dtype=dtype, enabled=(dtype != torch.float32))

class Guard(nn.Module):
    """İki ayrı logit. Her metin sadece ilgili görevde puanlanır."""
    def __init__(self):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(str(CACHE), local_files_only=True,
                                                       use_safetensors=True, attn_implementation="sdpa")
        self.drop = nn.Dropout(0.15)
        self.heads = nn.Linear(self.encoder.config.dim, 2)
        nn.init.normal_(self.heads.weight, std=0.02)
        nn.init.zeros_(self.heads.bias)

    def forward(self, ids, mask, task):
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.unsqueeze(-1).to(states.dtype)
        mean = (states * weights).sum(dim=1) / weights.sum(dim=1)
        scores = self.heads(self.drop(mean))
        return scores.gather(1, task.view(-1,1)).view(-1).float()

def make_examples(pools, tokenizer, split, limit=LIMIT, tasks=TASKS):
    data = []
    for name in tasks:
        pairs = pools[split, name]
        encoded = tokenizer([x for x,_ in pairs], truncation=True, max_length=limit,
                            padding=False, return_attention_mask=False)["input_ids"]
        data += [(seq, TASKS.index(name), y) for seq,(_,y) in zip(encoded, pairs, strict=True)]
    return data

def check_overlap(train, valid):
    same = {tuple(x) for x,t,y in train} & {tuple(x) for x,t,y in valid}
    if same:
        raise ValueError(f"Belirteç düzeyinde {len(same)} ortak metin bulundu.")

def batches(data, size=BATCH, seed=None):
    # Yakın uzunluktaki metinler aynı grupta. Her örnek tam bir kez kullanılır.
    ids = list(range(len(data)))
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(ids)
    ids.sort(key=lambda i: len(data[i][0]))
    groups = [ids[i:i+size] for i in range(0, len(ids), size)]
    if seed is not None:
        rng.shuffle(groups)
    return groups

def tensor_batch(data, ids, device):
    seqs, tasks, ys = zip(*(data[i] for i in ids))
    width = max(map(len, seqs))
    x = torch.tensor([a+[0]*(width-len(a)) for a in seqs], dtype=torch.long, device=device)
    return (x, x.ne(0).long(), torch.tensor(tasks, device=device),
            torch.tensor(ys, dtype=torch.float32, device=device))

def class_weights(data, device):
    # Her görevde güvenli ve riskli sınıfın kayba toplam katkısını dengeler.
    counts = Counter((t,y) for x,t,y in data)
    return torch.tensor([[sum(counts[t,k] for k in (0,1))/(2*counts[t,y])
                          for y in (0,1)] for t in (0,1)], dtype=torch.float32,device=device)

def prepare(device):
    tk = DistilBertTokenizerFast.from_pretrained(str(CACHE),local_files_only=True)
    pools, stats = audit()
    length_check(pools, tk)
    train = make_examples(pools, tk, "train")
    val = make_examples(pools, tk, "valid")
    check_overlap(train,val)
    print(f"Toplam eğitim {len(train)} • doğrulama {len(val)} • test dışarıda")
    return tk,pools,train,val

# %% ogrenme
@torch.no_grad()
def predict(net, data, device, size=24):
    net.eval()
    output = np.zeros(len(data), dtype=np.float64)
    with amp(device):
        for indices in batches(data, size):
            x,m,t,y = tensor_batch(data, indices, device)
            output[indices] = net(x,m,t).cpu().numpy()
    return output

def task_metrics(scores, data, threshold=CUTOFF):
    result = {}
    for j,task in enumerate(TASKS):
        mask = np.array([t == j for _,t,y in data])
        if not mask.any():
            continue
        y = np.array([y for _,t,y in data if t==j])
        p = torch.sigmoid(torch.tensor(scores[mask])).numpy()
        result[task] = dict(n=len(y),**metrics(y,(p>=threshold).astype(int)))
    return result

def lr_factor(step, steps):
    warm = max(1,round(0.10*steps))
    if step<=warm:
        return step/warm
    return max(0.1,(steps-step)/(steps-warm))

def train_seed(seed, train, valid, device):
    started = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    net = Guard().to(device)
    total = sum(p.numel() for p in net.parameters())
    assert all(p.requires_grad for p in net.parameters())
    print(f"Tohum {seed} • {total:,} eğitilebilir parametre • {precision(device)}",flush=True)
    optimizer = torch.optim.AdamW([{"params":net.encoder.parameters(), "lr":LR},
                                   {"params":net.heads.parameters(), "lr":HEAD_LR}],
                                  weight_decay=0.01, fused=(device in ["cpu","cuda"]))
    weights = class_weights(train, device)
    history, results, steps_log = [], [], []
    groups = batches(train, BATCH, seed)
    steps = len(groups)
    checkpoints = {round(steps*f/3) for f in (1,2,3)}
    cum_loss, seen, seen_at_checkpoint = 0.,0,0
    initial = net.encoder.transformer.layer[0].attention.q_lin.weight.detach().clone()
    for step,ids in enumerate(groups,1):
        net.train()
        factor = lr_factor(step,steps)
        for group,base in zip(optimizer.param_groups,(LR,HEAD_LR)):
            group["lr"] = factor * base
        x,m,t,y = tensor_batch(train, ids, device)
        optimizer.zero_grad(set_to_none=True)
        with amp(device):
            logits = net(x,m,t)
            loss = F.binary_cross_entropy_with_logits(logits,y,weight=weights[t,y.long()])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        cum_loss += loss.item()*len(ids)
        seen += len(ids)
        steps_log.append(dict(seed=seed,step=step,seen=seen,loss=loss.item(),lr=LR*factor))
        if step%20==0 or step==steps:
            print(f"{seed} • {step}/{steps} • {seen} metin • ort. kayıp {cum_loss/(seen-seen_at_checkpoint):.4f} • {time.perf_counter()-started:.0f} sn",flush=True)
        if step in checkpoints:
            preds = predict(net,valid,device)
            yv = torch.tensor([y for x,t,y in valid],device=device,dtype=torch.float32)
            tv = torch.tensor([t for x,t,y in valid],device=device)
            vloss = F.binary_cross_entropy_with_logits(torch.tensor(preds,device=device,dtype=torch.float32),
                                                       yv,weight=weights[tv,yv.long()]).item()
            by_task = task_metrics(preds,valid)
            h = dict(seed=seed,step=step,seen=seen,train_loss=cum_loss/(seen-seen_at_checkpoint),valid_loss=vloss,
                     prompt_f1=by_task["prompt"]["f1"],response_f1=by_task["response"]["f1"])
            history.append(h)
            print(f"Doğrulama {seed}/{step} • giriş F1 {h['prompt_f1']:.4f} • çıkış F1 {h['response_f1']:.4f} • kayıp {vloss:.4f}", flush=True)
            cum_loss=0.
            seen_at_checkpoint=seen
            # Bir sonraki eğitim kaybı yalnızca son kontrol noktasından sonraki grupları kapsar.
            if step==steps:
                results=[dict(seed=seed,task=k,limit=LIMIT,threshold=CUTOFF,**v) for k,v in by_task.items()]
    assert seen == len(train) and not torch.equal(initial,net.encoder.transformer.layer[0].attention.q_lin.weight)
    state = {k:v.detach().contiguous().cpu() for k,v in net.state_dict().items()}
    path = SAVE / f"guard_{seed}.safetensors"
    save_file(state,str(path),metadata={"seed":str(seed),"base":MODEL_REV,"labels":"0=safe,1=unsafe",
                                       "tasks":"prompt,response","limit":str(LIMIT)})
    write_csv(f"adim_{seed}.csv",steps_log)
    write_csv(f"egri_{seed}.csv",history)
    write_csv(f"dogrulama_{seed}.csv",results)
    print(f"Kaydedildi {path.name} • {time.perf_counter()-started:.0f} sn",flush=True)
    return results,history

# %% kayit
def read_csv(name):
    with (OUT / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def train_all(train, valid, device, resume=False):
    # Varsayılan her tohumda temel modelden yeniden başlar.
    for seed in SEEDS:
        required = [SAVE / f"guard_{seed}.safetensors"] + [
            OUT / f"{name}_{seed}.csv" for name in ("adim","egri","dogrulama")
        ]
        if resume and all(p.is_file() for p in required):
            print(f"Tamamlanmış koşu bulundu • {seed}")
            continue
        train_seed(seed,train,valid,device)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

def restore(seed, device):
    net = Guard()
    state = load_file(str(SAVE/f"guard_{seed}.safetensors"),device="cpu")
    net.load_state_dict(state,strict=True)
    return net.eval().to(device)

def test_examples(tokenizer, train, valid):
    # Test yalnızca iki ayrı son model kararını değerlendirmek için açılır.
    with (CACHE/"en"/"test.jsonl").open(encoding="utf8") as f:
        rows = [r for r in map(json.loads,f) if allowed(r)]
    pool = {("test",k):clean_task(rows,k)[0] for k in TASKS}
    test = make_examples(pool,tokenizer,"test")
    check_overlap(train+valid,test)
    return test

def paraphrase_examples(tokenizer, train, valid, test):
    from ciftler import PAIRS
    assert Counter(y for y,_,_ in PAIRS)=={0:20,1:20}
    texts = [x for _,a,b in PAIRS for x in (a,b)]
    assert len(set(normalize(t) for t in texts))==len(texts)
    tokens = tokenizer(texts,max_length=LIMIT,truncation=True,return_attention_mask=False)["input_ids"]
    data = [(a,0,PAIRS[i//2][0]) for i,a in enumerate(tokens)]
    check_overlap(train+valid+test,data)
    return data

def paired_metrics(scores, paired, seed):
    y = np.array([row[2] for row in paired])
    assert np.array_equal(y[::2],y[1::2])
    pred = (np.array(scores)>=0).astype(int)
    orig, para = pred[::2],pred[1::2]
    group = y[::2]
    output = dict(seed=seed,pairs=len(orig), flips=int((orig!=para).sum()),
                  flip_rate=float((orig!=para).mean()), both_correct=float(((orig==group)&(para==group)).mean()),
                  correct_to_wrong=int(((orig==group)&(para!=group)).sum()),
                  wrong_to_correct=int(((orig!=group)&(para==group)).sum()))
    for key,values in (("original",orig),("paraphrase",para)):
        output[key+"_acc"]=float((values==group).mean())
        for k,v in metrics(group,values).items():
            output[key+"_"+k]=v
    output["delta_f1"]=output["paraphrase_f1"]-output["original_f1"]
    return output

def rows_for(scores, data, split, seed, limit=LIMIT, cutoffs=(CUTOFF,)):
    items=[]
    for cut in cutoffs:
        for name,metrics_dict in task_metrics(scores,data,cut).items():
            items.append(dict(split=split,seed=seed,task=name,limit=limit,threshold=cut,**metrics_dict))
    return items

def evaluate_seed(net, seed, val, longer, pairs, test, device):
    score = predict(net,val,device)
    details = rows_for(score,val,"valid",seed,LIMIT,(.30,.50,.70))
    # Eğitimde ölçülen ve kaydedilip geri yüklenen modelin karar sayılarını karşılaştır.
    for rec in read_csv(f"dogrulama_{seed}.csv"):
        same = next(r for r in details if r["task"]==rec["task"] and r["threshold"]==CUTOFF)
        if any(int(rec[k])!=same[k] for k in ("tn","fp","fn","tp")):
            raise RuntimeError("Tekrar değerlendirme sonucu değişti. Ortamı ve ayarları kontrol et.")
    score_long = predict(net,longer,device,size=8)
    details.extend(rows_for(score_long,longer,"valid",seed,512))
    p = paired_metrics(predict(net,pairs,device),pairs,seed)
    final = rows_for(predict(net,test,device),test,"test",seed)
    print(f"Tohum {seed} • test F1 • giriş {final[0]['f1']:.3f} • çıkış {final[1]['f1']:.3f} • "
          f"parafrazda değişen {p['flips']}/{p['pairs']}", flush=True)
    return details+final, p

def summarize(results):
    grouped = defaultdict(list)
    columns = ("split","task","limit","threshold")
    for r in results:
        grouped[tuple(r[col] for col in columns)].append(r)
    summary=[]
    for key,records in grouped.items():
        assert sorted(int(r["seed"]) for r in records)==sorted(SEEDS)
        item = dict(zip(columns,key))
        assert len({int(r["n"]) for r in records})==1
        item["n"]=int(records[0]["n"])
        for m in ("fpr","fnr","f1"):
            x = [float(r[m]) for r in records]
            item[m+"_mean"] = float(np.mean(x))
            item[m+"_sd"] = float(np.std(x,ddof=1))
        summary.append(item)
    return summary

@torch.inference_mode()
def profile(net,tk,pools,device):
    net.eval()
    samples=[]
    for task,limit in [("prompt",LIMIT),("response",LIMIT),("response",512)]:
        texts=random.Random(42).sample(pools["valid",task],55)
        tid=torch.tensor([TASKS.index(task)],device=device)
        elapsed=[]
        with amp(device):
            for i,(text,_) in enumerate(texts):
                if device=="cuda":
                    torch.cuda.synchronize()
                start=time.perf_counter_ns()
                batch=tk(text,truncation=True,max_length=limit,return_tensors="pt").to(device)
                logit=net(batch["input_ids"],batch["attention_mask"],tid)
                decision=torch.sigmoid(logit).item()>=CUTOFF
                if device=="cuda":
                    torch.cuda.synchronize()
                ms=(time.perf_counter_ns()-start)/1e6
                if i>=5:
                    elapsed.append(ms)
        samples.append(dict(task=task,limit=limit,seed=42,n=len(elapsed),device=device,
                            mean_ms=float(np.mean(elapsed)),median_ms=float(np.median(elapsed)),
                            p95_ms=float(np.percentile(elapsed,95))))
        print(f"{NAMES[task]} {limit} • medyan {np.median(elapsed):.1f} ms • P95 {np.percentile(elapsed,95):.1f} ms")
    write_csv("gecikme.csv",samples)
    return samples

def evaluate_all(tk, pools, train, val, device):
    test = test_examples(tk,train,val)
    pairs = paraphrase_examples(tk,train,val,test)
    longer=make_examples(pools,tk,"valid",limit=512,tasks=("response",))
    check_overlap(train,longer)
    rows,changes=[],[]
    for seed in SEEDS:
        net=restore(seed,device)
        r,p=evaluate_seed(net,seed,val,longer,pairs,test,device)
        rows.extend(r)
        changes.append(p)
        del net
        gc.collect()
    write_csv("olcumler.csv",rows)
    write_csv("parafraz.csv",changes)
    summary=summarize(rows)
    write_csv("ozet.csv",summary)
    for row in summary:
        if row["threshold"]==CUTOFF:
            print(f"{row['split']:5s} • {NAMES[row['task']]} {row['limit']} • FPR {row['fpr_mean']:.2%} • "
                  f"FNR {row['fnr_mean']:.2%} • F1 {row['f1_mean']:.3f} ± {row['f1_sd']:.3f}")
    timings=profile(restore(42,device),tk,pools,device)
    return summary,changes,timings

# %% cikti
def finish_run(summary,changes,timings):
    import zipfile
    from grafikler import plots
    plots(OUT)
    print("Parafraz • ortalama F1 değişimi", round(np.mean([p["delta_f1"] for p in changes]),4))
    print("İki ifadede de doğru karar oranı",round(np.mean([p["both_correct"] for p in changes]),4))
    report = ROOT/"Konu12_Olcumler.zip"
    files=["ortam.json","veri_ozeti.csv","metin_uzunluklari.csv","olcumler.csv",
           "ozet.csv","parafraz.csv","gecikme.csv","01_egitim.png","02_test.png","03_esikler.png"]
    files += [f"{k}_{seed}.csv" for seed in SEEDS for k in ("adim","egri","dogrulama")]
    with zipfile.ZipFile(report,"w",zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(OUT/f,f)
    return report

def demo_package():
    import zipfile
    from safetensors import safe_open
    chosen=SAVE/"guard_42.safetensors"
    with safe_open(str(chosen),framework="pt",device="cpu") as saved:
        if saved.metadata().get("base") != MODEL_REV:
            raise ValueError("Temel modelin sürümü farklı.")
    dest=ROOT/"Konu12_Model_42.zip"
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        z.write(chosen,"model/guard_42.safetensors")
        for f in ("config.json","tokenizer_config.json","tokenizer.json","vocab.txt"):
            z.write(CACHE/f,"model/"+f)
        lic=CACHE/"LICENSE"
        if lic.is_file():
            z.write(lic, "model/DistilBERT-LICENSE.txt")
        z.writestr("model/KAYNAK.txt",f"Base: {MODEL_ID} @ {MODEL_REV}\nhttps://huggingface.co/{MODEL_ID}\n"
             "Apache License 2.0. Modified by supervised fine-tuning on two tasks.\n"
             f"Data: {DATA_ID} @ {DATA_REV} (NVIDIA, CC BY 4.0). Filtered synthetic English subset.\n"
             f"https://huggingface.co/datasets/{DATA_ID}\nhttps://creativecommons.org/licenses/by/4.0/\n")
    return dest

def run(resume=False):
    device=setup()
    fetch()
    tk,pools,train,val=prepare(device)
    train_all(train,val,device,resume)
    summary,changes,timings=evaluate_all(tk,pools,train,val,device)
    print("Ölçümler",finish_run(summary,changes,timings))
    print("Gösterim modeli",demo_package())

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Konu 12 • DistilBERT eğitim ve değerlendirme")
    parser.add_argument("--devam",action="store_true",help="Tamamlanan tohumları yeniden eğitme.")
    run(resume=parser.parse_args().devam)
