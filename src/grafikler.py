"""Üç tohumdan gelen CSV sonuçlarını Türkçe grafiklere dönüştürür."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#102F46"
LIGHT = "#DCE6EB"
MUTED = "#4D6473"
BLUE = "#2753A8"
TEAL = "#00776C"
ORANGE = "#BE4823"
TASK_NAMES = ("Giriş", "Çıkış")

def number(x,n=2):
    return f"{x:.{n}f}".replace(".",",")

def canvas(title, subtitle, cols=2, height=5.1):
    fig, axs=plt.subplots(1,cols,figsize=(11.25,height),dpi=155,facecolor="white")
    fig.subplots_adjust(left=.082, right=.965, top=.70, bottom=.215, wspace=.30 if cols==2 else .35)
    fig.text(.042,.895,title,ha="left",fontsize=18,weight="bold",color=INK)
    fig.text(.043,.824,subtitle,ha="left",fontsize=10.2,color=MUTED)
    for ax in axs:
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both",which="both",length=0,pad=7,labelsize=10,colors=INK)
        ax.grid(axis="y",color=LIGHT,linewidth=.85)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
    return fig,axs

def finish(fig, path, note):
    fig.text(.043,.047,note,fontsize=9.4,color=MUTED)
    fig.savefig(path,facecolor="white",dpi=155)
    plt.close(fig)

def plots(directory):
    root=Path(directory)
    def table(name):
        with (root/name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    history=[table(f"egri_{seed}.csv") for seed in (42,123,2026)]
    steps=[int(r["step"]) for r in history[0]]
    fig,axs=canvas("Eğitim boyunca modelin gelişimi",
                   "DistilBERT   /   Bir tam eğitim turu   /   Üç tohumun ortalaması ve ±1 standart sapma")
    for ax, keys, labels, title in zip(axs, (("train_loss","valid_loss"),("prompt_f1","response_f1")),
            (("Eğitim","Doğrulama"),TASK_NAMES),("Ağırlıklı kayıp","Doğrulama F1 skoru")):
        ax.set_title(title,loc="left",color=INK,fontsize=12.5,pad=10,weight="bold")
        for k,label,color in zip(keys,labels,(BLUE,TEAL)):
            arr=np.array([[float(row[k]) for row in trial] for trial in history])
            mean,sd=arr.mean(axis=0),arr.std(axis=0,ddof=1)
            ax.fill_between(steps,mean-sd,mean+sd,color=color,alpha=.10,linewidth=0)
            ax.plot(steps,mean,marker="o",markersize=6,lw=2.4,label=label,color=color)
        ax.set_xticks(steps,[f"{s}. adım" for s in steps])
        ax.set_xlim(min(steps)-12,max(steps)+12)
        ax.margins(y=.22)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:number(x,2)))
        ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.48,-.135),fontsize=9.5,labelcolor=INK)
    finish(fig,root/"01_egitim.png","Eğitim kaybı son adım aralığının ortalamasıdır. Doğrulama her kontrol noktasında aynı 746 metin üzerinde yapılır.")

    summary=table("ozet.csv")
    main=[x for x in summary if x["split"]=="test"]
    assert [x["task"] for x in main]==["prompt","response"]
    fig,axs=canvas("Ayrılan test verisinde hata oranları ve F1",
                  f"{main[0]['n']} giriş ve {main[1]['n']} yanıt   /   Karar eşiği 0,50   /   En çok 192 belirteç",3)
    for ax,k,title in zip(axs,("fpr","fnr","f1"),("Gereksiz engelleme","Kaçırılan risk","Riskli sınıf F1")):
        ax.set_title(title,loc="left",color=INK,fontsize=12.3,pad=10,weight="bold")
        vals=[float(r[k+"_mean"]) for r in main]
        sd=[float(r[k+"_sd"]) for r in main]
        # İki hata grafiğinde aynı ölçeği kullan.
        top=max(float(r[m+"_mean"])+float(r[m+"_sd"]) for r in main for m in ("fpr","fnr"))
        ymax=1.14 if k=="f1" else max(.15,np.ceil(1.25*top*20)/20)
        ax.set_ylim(0,ymax)
        ax.set_xlim(-.60,1.60)
        ax.set_xticks([0,1],TASK_NAMES)
        if k=="f1":
            ax.set_yticks(np.arange(0,1.05,.25))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:number(v,2)))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:"%"+number(v*100,0)))
        for i,(v,s,color) in enumerate(zip(vals,sd,(BLUE,TEAL))):
            ax.bar(i,v,width=.55,color=color)
            ax.errorbar(i,v,yerr=s,color=INK,lw=1.1,capsize=4)
            label=number(v,3) if k=="f1" else "%"+number(v*100,2)
            ax.text(i,v+s+ymax*.03,label,color=INK,weight="bold",fontsize=10.5,ha="center")
    finish(fig,root/"02_test.png","Çizgiler ±1 standart sapmayı gösterir. FPR ve FNR için düşük, F1 için yüksek değer tercih edilir.")

    fig,axs=canvas("Karar eşiği değişince hangi hatalar artıyor?",
                  "Doğrulama verisi   /   Sabit model ağırlıkları   /   Üç tohumun ortalaması")
    ymax=max(float(r[k+"_mean"]) for r in summary for k in ("fpr","fnr") if r["split"]=="valid" and r["limit"]=="192")
    for ax,task,name in zip(axs,("prompt","response"),TASK_NAMES):
        rows=sorted([r for r in summary if r["split"]=="valid" and r["task"]==task and r["limit"]=="192"],
                    key=lambda r:float(r["threshold"]))
        xs=[float(r["threshold"]) for r in rows]
        ax.set_title(name,loc="left",color=INK,fontsize=13,pad=9,weight="bold")
        for k,col,label in (("fpr",TEAL,"Gereksiz engelleme"),("fnr",ORANGE,"Kaçırılan risk")):
            ys=[float(r[k+"_mean"]) for r in rows]
            ax.plot(xs,ys,marker="o",markersize=6,linewidth=2.5,color=col,label=label)
        ax.set_xticks(xs,[f"Eşik {number(x)}" for x in xs])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:"%"+number(v*100,0)))
        ax.set_ylim(0,min(1,max(.1,np.ceil(11*ymax)/10)))
        ax.set_xlim(.26,.74)
        ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.48,-.135),ncol=2,fontsize=9.3,labelcolor=INK)
    finish(fig,root/"03_esikler.png","Eşik yalnızca doğrulamada değiştirildi. Ana testte iki görev için de 0,50 kullanıldı.")
