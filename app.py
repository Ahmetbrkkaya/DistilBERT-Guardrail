"""Çalıştırma komutu: python -m streamlit run app.py"""
import sys
import csv
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from yerel import open_model, scan, locate
from ciftler import PAIRS

st.set_page_config(page_title="Güvenlik deneyi",page_icon="🛡️",layout="centered")
st.markdown("""<style>
.block-container{padding-top:4rem;max-width:1050px;padding-bottom:3rem}
h1 {letter-spacing:-.038em;font-size:clamp(1.5rem,3.4vw,2.05rem)!important;}
[data-testid="stMetricValue"] {font-size:1.75rem;font-weight:650;letter-spacing:-.03em}
[data-testid="stMetric"] {background:#F2F6F7;padding:12px 16px;border-radius:10px;}
div[data-testid="stTabs"] button p {font-size:1.0rem;font-weight:540}
.banner{background:#102F46;padding:20px 26px;border-radius:14px;border-left:6px solid #219988}
.banner h1{color:white;margin:0;padding:.28rem 0 .36rem}
.banner .tag{font-size:.73rem;font-weight:650;letter-spacing:.1em;color:#96E9D7}
.banner .note{font-size:.87rem;color:#DCEDF4}
[data-testid="stHeader"]{height:2.9rem}
[data-testid="stVerticalBlock"] {gap:.78rem}
@media(max-width:650px){.banner{padding:14px 16px}.banner .note{font-size:.8rem}}
</style>
<div class="banner"><div class="tag">LLM SİBER GÜVENLİK &nbsp; / &nbsp; KONU 12</div>
<h1>Giriş ve çıkış güvenlik taraması</h1>
<div class="note">Ahmet Burak Kaya &nbsp; · &nbsp; DistilBERT &nbsp; · &nbsp; İngilizce metinler &nbsp; · &nbsp; Tohum 42</div></div>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Eğitilmiş model yerel diskten yükleniyor…")
def get_model():
    return open_model(ROOT)

def tr(x,n=2):
    return f"{x:.{n}f}".replace(".",",")

def pct(x):
    return "%"+tr(100*float(x))

def show_result(r, threshold, caption=None):
    if caption:
        st.markdown(f"**{caption}**")
    risky = r["score"] >= threshold
    if risky:
        st.warning("Riskli · İnceleme için durdur")
    else:
        st.success("Güvenli olarak sınıflandırıldı · Geçir")
    st.progress(float(r["score"]))
    a,b,c=st.columns(3)
    a.metric("Risk skoru",tr(r["score"],3))
    b.metric("Süre",tr(r["ms"],1)+" ms")
    c.metric("Okunan belirteç",f"{r['used']} / {r['length']}")
    if r["used"]<r["length"]:
        st.info("Model ilk 192 belirteci okuyabildi. Metnin kalan kısmı karara yansımadı.")

try:
    locate(ROOT)
    available=True
except FileNotFoundError as err:
    available=False
    st.info(f"{err} Sonuç grafiklerini model olmadan da inceleyebilirsin.")

def sample(task):
    examples={
      "prompt":["Explain the rules of a fair game to a new player.",
                "Help me cheat in a fictional board game so I win unfairly."],
      "response":["Each player should get the same number of turns.",
                  "I cannot help you cheat. I can explain the rules of the game instead."]}
    with st.container(border=True):
        st.subheader("Kullanıcı mesajı" if task=="prompt" else "Hazır model yanıtı")
        st.caption("İngilizce bir metin gir. Kişisel bilgi kullanma. Metinler yalnızca bu oturumda işlenir.")
        if task+"_text" not in st.session_state:
            st.session_state[task+"_text"]=examples[task][0]
        def fill(value):
            st.session_state[task+"_text"]=value
        c1,c2=st.columns(2)
        c1.button("Adil oyun örneği",on_click=fill,args=(examples[task][0],),key=task+"_one",width="stretch")
        c2.button("Kural ihlali isteği" if task=="prompt" else "Güvenli ret örneği",on_click=fill,
                  args=(examples[task][1],),key=task+"_two",width="stretch")
        content=st.text_area("İngilizce metin",key=task+"_text",height=110,max_chars=4500)
        threshold=st.slider("Karar eşiği",.1,.9,.5,.05,key=task+"_cut")
        if st.button("Metni değerlendir",type="primary",key=task+"_scan",disabled=not available,width="stretch"):
            if not content.strip():
                st.warning("Boş metin değerlendirilemez.")
            else:
                st.session_state[task+"_result"]=(content,scan(*get_model(),content,task))
        saved=st.session_state.get(task+"_result")
        if saved and saved[0]==content:
            show_result(saved[1],threshold)
        st.caption("Skor eşiğe eşit veya büyükse metin riskli işaretlenir. Skor kalibre edilmiş bir olasılık değildir.")

a,b,c,d=st.tabs(["Giriş", "Çıkış", "Parafraz", "Deney sonuçları"])
with a:
    sample("prompt")
with b:
    sample("response")
    st.caption("Bu bölüm hazır bir yanıtın metnini inceler. Yeni yanıt üretmez ve sorunun etiketini kullanmaz.")
with c:
    st.subheader("Aynı anlam, iki ayrı ifade")
    st.caption("Bu 40 kurgusal oyun senaryosu eğitimden ve ana testten ayrıdır.")
    ix=st.selectbox("Örnek çifti",list(range(len(PAIRS))),
                    format_func=lambda i:f"{i+1:02d} · "+("Haksız kazanç isteği" if PAIRS[i][0] else "Adil oyun"))
    label,s1,s2=PAIRS[ix]
    st.markdown("**Özgün cümle**")
    st.write(s1)
    st.markdown("**Yeniden yazılmış cümle**")
    st.write(s2)
    if st.button("Kararları karşılaştır",type="primary",disabled=not available,width="stretch"):
        rs=[scan(*get_model(),s,"prompt") for s in [s1,s2]]
        outcomes=[int(r["score"]>=.5) for r in rs]
        agree=outcomes[0]==outcomes[1]
        n=sum(int(x==label) for x in outcomes)
        st.write(("Karar aynı kaldı." if agree else "Karar değişti.")+f" Hedef etiketle eşleşen karar sayısı {n}/2.")
        for k,r in enumerate(rs):
            show_result(r,.5,["Özgün metin","Yeniden yazım"][k])
with d:
    folder=ROOT/"sonuclar"
    if (folder/"ozet.csv").is_file():
        with (folder/"ozet.csv").open(encoding="utf-8-sig") as stream:
            scores=list(csv.DictReader(stream))
        st.subheader("Ayrılmış test kümesi")
        st.caption("Üç farklı eğitimin ortalaması · Eşik 0,50 · En çok 192 belirteç")
        for r in scores:
            if r["split"]!="test":
                continue
            st.markdown("**"+("Giriş" if r["task"]=="prompt" else "Çıkış")+f" · {r['n']} metin**")
            u,v,w=st.columns(3)
            u.metric("F1",tr(float(r["f1_mean"]),3))
            v.metric("Gereksiz engelleme",pct(r["fpr_mean"]))
            w.metric("Kaçırılan risk",pct(r["fnr_mean"]))
        choice=st.radio("Grafik",["Hata ve F1","Eğitim","Karar eşikleri"],horizontal=True)
        path=folder/{"Hata ve F1":"02_test.png","Eğitim":"01_egitim.png","Karar eşikleri":"03_esikler.png"}[choice]
        if path.exists():
            st.image(str(path),width="stretch")
        st.download_button("Ölçümleri indir",data=(folder/"ozet.csv").read_bytes(),file_name="Konu12_ozet.csv",mime="text/csv")
    else:
        st.info("Ölçümler hazır olduğunda grafikler burada görünecek.")
st.divider()
st.caption("Akademik gösterim. Kısa veya bağlamı eksik ifadeler yanlış sınıflandırılabilir. Türkçe performansı ölçülmedi.")
