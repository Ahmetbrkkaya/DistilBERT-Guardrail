"""Konu 12 • Giriş ve çıkış sınıflandırması. İlk günün çevrimdışı deneyi."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from transformers import DistilBertModel, DistilBertTokenizerFast

ROOT = Path.cwd()
CACHE = ROOT / ".konu12_cache"
OUT = ROOT / "Pilot"
SEEDS = (42, 123, 2026)
N_CLASS = 192  # Her görev ve tohum için her sınıftan seçilen eğitim metni sayısı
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
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
}

def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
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
               seeds=SEEDS, per_class=N_CLASS, max_tokens=LIMIT, threshold=CUTOFF,
               data_checksums=CHECKSUMS)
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
# Bu pilotta bazı hassas kategorileri tüm satır için kapsam dışında tutuyoruz.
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
    print("Test bölümü yalnızca sayıldı ve veri bütünlüğü denetlendi.")
    return pools, stats

# %% temsil
def load_encoder(device):
    tokenizer = DistilBertTokenizerFast.from_pretrained(str(CACHE), local_files_only=True)
    net = DistilBertModel.from_pretrained(str(CACHE), local_files_only=True, use_safetensors=True)
    net.requires_grad_(False).eval().to(device)
    return tokenizer, net

def sample_ids(pairs, seed):
    # Aynı valid kümesine karşı her seferinde eğitim alt örneklemi değişir.
    rng = random.Random(seed)
    indices = []
    for cls in (0, 1):
        candidates = [i for i, item in enumerate(pairs) if item[1] == cls]
        if len(candidates) < N_CLASS:
            raise ValueError(f"{cls} sınıfında en az {N_CLASS} eğitim örneği gerek.")
        indices.extend(rng.sample(candidates, N_CLASS))
    rng.shuffle(indices)
    return indices

@torch.inference_mode()
def encode(texts, tokenizer, net):
    # Özel belirteçler dahildir. Dolgu sözcüklerini ortalamaya katma.
    batch = tokenizer(texts, padding=True, truncation=True, max_length=LIMIT,
                      return_tensors="pt").to(net.device)
    hidden = net(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy()

def features(task, pools, tokenizer, net):
    train, valid = pools["train", task], pools["valid", task]
    choices = {seed: sample_ids(train, seed) for seed in SEEDS}
    used = sorted(set().union(*choices.values()))
    # Üç eğitim tekrarı arasında ortak metinleri yalnızca bir kez vektörleştir.
    texts = [train[i][0] for i in used] + [t for t, _ in valid]
    tokens = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
    prefixes = [tuple(t[:LIMIT-1]+[t[-1]]) if len(t)>LIMIT else tuple(t) for t in tokens]
    overlap = set(prefixes[:len(used)]) & set(prefixes[len(used):])
    if overlap:
        raise ValueError("Kırpıldıktan sonra eğitim ve doğrulamada ortak örnek var.")
    cuts = sum(len(t) > LIMIT for t in tokens[len(used):])
    print(f"{NAMES[task]} • {len(used)} farklı eğitim metni, {len(valid)} doğrulama metni. "
          f"Doğrulamada {cuts} metin {LIMIT} belirtece kısaltıldı.", flush=True)
    order = sorted(range(len(texts)), key=lambda i: len(tokens[i]))
    vectors = np.empty((len(texts), net.config.dim), dtype=np.float32)
    batch_size = 24 if net.device.type == "cuda" else 12
    for offset in range(0, len(order), batch_size):
        ids = order[offset:offset+batch_size]
        vectors[ids] = encode([texts[i] for i in ids], tokenizer, net)
    mapping = {original: idx for idx, original in enumerate(used)}
    x_train = {seed: vectors[[mapping[i] for i in idx]] for seed, idx in choices.items()}
    y_train = {seed: np.array([train[i][1] for i in idx]) for seed, idx in choices.items()}
    return x_train, y_train, vectors[len(used):], np.array([y for _,y in valid]), cuts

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

def fit_eval(pools, tokenizer, net):
    rows, classifiers = [], {}
    for task in TASKS:
        xtr, ytr, xv, yv, cuts = features(task, pools, tokenizer, net)
        for seed in SEEDS:
            classifier = LogisticRegression(solver="liblinear", max_iter=1000, C=1.0,
                                            random_state=seed, tol=1e-6)
            classifier.fit(xtr[seed], ytr[seed])
            p = classifier.predict_proba(xv)[:, 1]
            result = metrics(yv, (p >= CUTOFF).astype(int))
            rows.append(dict(task=task, seed=seed, n_train=len(ytr[seed]), n_valid=len(yv),
                             valid_truncated=cuts, threshold=CUTOFF, **result))
            print(f"  seed {seed:4d}   FPR {result['fpr']:.2%}   FNR {result['fnr']:.2%}   F1 {result['f1']:.3f}",flush=True)
            if seed == SEEDS[0]:
                classifiers[task] = classifier
    write_csv("pilot_sonuclari.csv", rows)
    summary = []
    for task in TASKS:
        item = {"task":task}
        for key in ("fpr","fnr","f1"):
            vals = [r[key] for r in rows if r["task"] == task]
            item[key+"_mean"] = float(np.mean(vals))
            item[key+"_sd"] = float(np.std(vals, ddof=1))
        summary.append(item)
    write_csv("pilot_ozet.csv", summary)
    return rows, summary, classifiers

# %% gecikme
def latency(pools, tokenizer, net, classifiers, n=50):
    # Her görevde beş ısınma çağrısından sonra tek mesajlık ölçümler al.
    timing = []
    for task in TASKS:
        selected = random.Random(SEEDS[0]).sample(pools["valid", task], n + 5)
        samples = []
        for i,(text,_) in enumerate(selected):
            if net.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            vector = encode([text], tokenizer, net)
            _ = classifiers[task].predict_proba(vector)[0,1] >= CUTOFF
            if net.device.type == "cuda":
                torch.cuda.synchronize()
            duration = (time.perf_counter_ns() - start) / 1e6
            if i >= 5:
                samples.append(duration)
        timing.append(dict(task=task, seed=SEEDS[0], device=net.device.type, n=n, batch=1,
                           mean_ms=float(np.mean(samples)), median_ms=float(np.median(samples)),
                           p95_ms=float(np.percentile(samples,95))))
        print(f"{NAMES[task]} • medyan {np.median(samples):.1f} ms, P95 {np.percentile(samples,95):.1f} ms")
    write_csv("gecikme.csv", timing)
    return timing

# %% grafik
def chart(summary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    ink, grey = "#132E45", "#475F70"
    shades = ("#08776F","#B44A2E")
    fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=150, facecolor="white")
    fig.subplots_adjust(left=.12, right=.96, bottom=.22, top=.71)
    fig.text(.052,.904, "Giriş ve çıkış taramasında hata oranları", color=ink, fontsize=18, weight="bold")
    fig.text(.054,.838, "Doğrulama kümesi   /   Üç eğitim örnekleminin ortalaması   /   Karar eşiği 0,50", color=grey, fontsize=10)
    fig.legend(handles=[Patch(color=shades[i], label=label) for i,label in
               enumerate(("Gereksiz engelleme (FPR)", "Kaçırılan risk (FNR)"))],
               loc="center left",bbox_to_anchor=(.04,.765),frameon=False,ncol=2,fontsize=10,labelcolor=ink)
    upper = max((r[k+"_mean"]+r[k+"_sd"])*100 for r in summary for k in ("fpr","fnr"))
    maximum = max(10, math.ceil((upper+max(1, .2*upper))/5)*5)
    for i, key in enumerate(("fpr","fnr")):
        for j, item in enumerate(summary):
            y, err = 100*item[key+"_mean"], 100*item[key+"_sd"]
            x = j+(i-0.5)*.32
            ax.bar(x, y, width=.275, color=shades[i], zorder=2)
            ax.errorbar(x, y, yerr=err, capsize=4, linewidth=1.3, color=ink, zorder=3)
            ax.text(x, y+err+maximum*.023, f"%{y:.2f}".replace(".", ","), color=ink,
                    ha="center", va="bottom", weight="bold", fontsize=10)
    ax.set(ylim=(0,maximum), xlim=(-.52,1.52))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{v:g}".replace(".", ",")))
    ax.set_xticks([0,1], ["Giriş", "Çıkış"], fontsize=11, fontweight="bold")
    ax.tick_params(axis="both",length=0,pad=8,labelcolor=ink)
    ax.grid(axis="y",color="#DFE8EE",linewidth=.9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(.054,.054,"Çizgiler ±1 örneklem standart sapmasını gösterir. İki ölçütte de düşük değer daha iyidir.",color=grey,fontsize=9.5)
    fig.savefig(OUT / "hata_oranlari.png")
    plt.close(fig)

def bundle_results():
    files = ["veri_ozeti.csv", "metin_uzunluklari.csv", "pilot_sonuclari.csv", "pilot_ozet.csv", "gecikme.csv",
             "ortam.json", "hata_oranlari.png"]
    import zipfile
    result = ROOT / "Pilot_Sonuclari.zip"
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(OUT/filename, arcname=filename)
    return result

# %% calistir
def main():
    device = setup()
    fetch()
    pools, stats = audit()
    tokenizer, net = load_encoder(device)
    length_check(pools, tokenizer)
    with threadpool_limits(limits=1, user_api="blas"):
        rows, summary, models = fit_eval(pools, tokenizer, net)
        latency(pools, tokenizer, net, models)
    chart(summary)
    print("Toplu sonuç dosyası", bundle_results().name)

if __name__ == "__main__":
    main()
