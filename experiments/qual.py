import sys,pickle;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;from PIL import Image
from config import *;from dataset import FireDataset
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'savefig.dpi':250})
P=pickle.load(open('results/cache/preds.pkl','rb'));th,_=pickle.load(open('results/cache/cand.pkl','rb'));S=pickle.load(open('results/cache/scores.pkl','rb'))['S'];rec=FireDataset('test').records
ids=[3046,2973,1508,2709];cap=['(a) both correct','(b) large fire','(c) small smoke','(d) sunset false alarm']
f,ax=plt.subplots(2,4,figsize=(7.2,2.95))
for r,(m,n,sm) in enumerate((('net','Dual-head','classifier'),('yolo','YOLOv8n','yolov8n'))):
    for a,i,t in zip(ax[r],ids,cap):
        a.imshow(Image.open(CACHE_DIR/rec[i]['path']));a.set_xticks([]);a.set_yticks([])
        for c,x1,y1,x2,y2 in P['net','test']['truths'][i]:a.add_patch(plt.Rectangle((x1*384,y1*288),(x2-x1)*384,(y2-y1)*288,fill=False,ec='lime',ls='--',lw=1.2))
        d=P[m,'test']['detections'][i];k=0
        for x1,y1,x2,y2,s,c in d:
            if s>=th[m][int(c)]:a.add_patch(plt.Rectangle((x1*384,y1*288),(x2-x1)*384,(y2-y1)*288,fill=False,ec=('#29b6f6','red')[int(c)],lw=1.3));k+=1
        q=S[sm,'test'][i];a.set_xlabel(f'fire {q[1]:.2f}, smoke {q[0]:.2f}'+('\n'+t if r else ''),labelpad=2);print(m,i,rec[i]['path'],'boxes',k,q,[b[0] for b in rec[i]['boxes']])
    ax[r,0].set_ylabel(n)
f.tight_layout(pad=.3,w_pad=.4,h_pad=1.1);f.savefig('results/figures/qual.png')
