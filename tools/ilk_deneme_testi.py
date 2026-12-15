"""13 Aralık denemesinin 9 sınıfa uyan 19 nesnesinde eski, v2 ve v3 modellerini karşılaştırır (bu nesneler eğitimde yok).

Kareler Streamlit ekran görüntülerinden kesildi (data/telefon_ilk_deneme/kesik).
Çalıştırma (proje kökünden): sunucu\\.venv\\Scripts\\python.exe tools\\ilk_deneme_testi.py
"""
import csv,json,numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
K='data/telefon_ilk_deneme/kesik/'; B=json.load(open('web/model/model_bilgisi.json',encoding='utf-8')); TR=[s['tr'] for s in B['siniflar']]; KU=[s['kutu'] for s in B['siniflar']]
R=[r for r in csv.DictReader(open('ciktilar/telefon_denemesi_1.csv',encoding='utf-8')) if r['gercek']!='—']; y=[TR.index(r['gercek']) for r in R]; T={}
for ad,p in (('eski','web/model/'),('v2','models/v2/'),('v3','models/v3/')):
    m=Interpreter(model_path=p+'model_float16.tflite',num_threads=6); m.allocate_tensors(); gi,ci=m.get_input_details()[0]['index'],m.get_output_details()[0]['index']; t=[];g=[]
    for r in R:
        i=Image.open(f"{K}{int(r['no']):02d}.png").convert('RGB'); k=min(i.size); x,q=(i.width-k)//2,(i.height-k)//2
        m.set_tensor(gi,np.asarray(i.crop((x,q,x+k,q+k)).resize((224,224),2,reducing_gap=None),np.float32)[None]); m.invoke(); o=m.get_tensor(ci)[0]; t.append(int(o.argmax())); g.append(float(o.max()))
    T[ad]=(t,g); d=[a==b for a,b in zip(t,y)]; print(ad,'dogru',sum(d),'/',len(d),'kutu',sum(KU[a]==KU[b] for a,b in zip(t,y)),'emin yanlis',sum(not a and b>=.6 for a,b in zip(d,g)))
for j,r in enumerate(R): print(r['nesne'],'|',r['gercek'],'|',' | '.join(f'{a}: {TR[T[a][0][j]]} {T[a][1][j]:.2f}' for a in T))
