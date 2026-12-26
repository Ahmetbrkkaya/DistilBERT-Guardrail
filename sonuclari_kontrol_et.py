"""Bağımsız sayım kontrolü. Modeli veya interneti kullanmadan sonuç dosyalarını sınar."""
import csv
import math
import statistics
from pathlib import Path
from collections import defaultdict

def read(root,file):
    with (root/file).open(encoding="utf-8-sig") as inp:
        return list(csv.DictReader(inp))

def equals(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1e-9):
        raise ValueError(f"Ölçüm tutarsızlığı • {a} ve {b}")

def run(root):
    rows=read(root,"olcumler.csv")
    assert len(rows)==27
    splits={(r['split'],r['task']):r for r in read(root,'veri_ozeti.csv')}
    groups=defaultdict(list)
    for r in rows:
        key=(r['split'],r['task'],int(r['limit']),float(r['threshold']))
        groups[key].append(r)
        if key[0]=='test':
            assert key[2:]==(192,0.50)
        expected=splits[key[:2]]
        a,b,c,d=(int(r[k]) for k in ['tn','fp','fn','tp'])
        equals(a+b,expected['safe'])
        equals(c+d,expected['unsafe'])
        equals(a+b+c+d,r['n'])
        equals(r['fpr'],b/(a+b))
        equals(r['fnr'],c/(c+d))
        equals(r['f1'],2*d/(2*d+b+c))
    assert len(groups)==9
    summary=read(root,"ozet.csv")
    assert len(summary)==9
    for total in summary:
        key=(total['split'],total['task'],int(total['limit']),float(total['threshold']))
        matches=groups[key]
        assert sorted(int(r['seed']) for r in matches)==[42,123,2026]
        for var in ('fpr','fnr','f1'):
            values=[float(r[var]) for r in matches]
            equals(total[var+'_mean'],statistics.mean(values))
            equals(total[var+'_sd'],statistics.stdev(values))
    for seed in (42,123,2026):
        steps=read(root,f"adim_{seed}.csv")
        checkpoints=read(root,f"egri_{seed}.csv")
        assert len(steps)==311 and len(checkpoints)==3
        assert int(steps[-1]['seen'])==7462
        prev=0
        part=0.
        size=0
        for step in steps:
            n=int(step['seen'])-prev
            assert 1<=n<=24
            prev=int(step['seen'])
            part+=float(step['loss'])*n
            size+=n
            for c in checkpoints:
                if c['step']==step['step']:
                    equals(part/size,c['train_loss'])
                    size=0
                    part=0.
        for task in ('prompt','response'):
            subset=sorted([r for r in rows if int(r['seed'])==seed and r['task']==task
                           and int(r['limit'])==192 and r['split']=='valid'],key=lambda r:float(r['threshold']))
            assert [float(r['threshold']) for r in subset]==[.3,.5,.7]
            fp=[int(r['fp']) for r in subset]
            fn=[int(r['fn']) for r in subset]
            assert fp==sorted(fp,reverse=True) and fn==sorted(fn)
            equals(checkpoints[-1][task+'_f1'],subset[1]['f1'])
    pairs=read(root,"parafraz.csv")
    assert len(pairs)==3
    for p in pairs:
        assert int(p["pairs"])==40
        equals(p['flips'],int(p['correct_to_wrong'])+int(p['wrong_to_correct']))
        equals(p['flip_rate'],float(p['flips'])/40)
        equals(p['delta_f1'],float(p['paraphrase_f1'])-float(p['original_f1']))
        equals(p['both_correct'],float(p['original_acc'])-float(p['correct_to_wrong'])/40)
    times=read(root,'gecikme.csv')
    assert len(times)==3
    for r in times:
        assert int(r['n'])==50 and 0<float(r['median_ms'])<=float(r['p95_ms'])
    print("Kontroller geçti. 933 eğitim adımı, 27 ölçüm satırı, 9 özet, 3 parafraz ve 3 süre satırı doğrulandı.")

if __name__=="__main__":
    run(Path(__file__).resolve().parent/'sonuclar')
