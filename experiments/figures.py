import sys,json,pickle,csv;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
import os
YOLO_W='yolo/runs/yolov8n/weights/best.pt' if os.path.exists('yolo/runs/yolov8n/weights/best.pt') else 'outputs/yolov8n_best.pt'
import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from PIL import Image
from sklearn.metrics import roc_auc_score
from config import *; from dataset import FireDataset; from utils import average_precision,only_class
import compare as C
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.linewidth':.6,'legend.frameon':False,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
B,O='#1f4e79','#d1781f'
Q=pickle.load(open('results/cache/scores.pkl','rb'));P=pickle.load(open('results/cache/preds.pkl','rb'));A=json.load(open('results/analysis.json'));A2=json.load(open('results/analysis2.json'));S,df,L=Q['S'],Q['df'],Q['L'];cur=pickle.load(open('results/cache/curves.pkl','rb'))
rec=FireDataset('test').records
def dh(r):
    a=np.asarray(Image.open(CACHE_DIR/r['path']).convert('L').resize((17,16),Image.BILINEAR)).astype(int);return (a[:,1:]>a[:,:-1]).ravel()
def main():
    R={}; any_=L.any(1)
    print('== ANY-ALARM (fire or smoke)')
    H={}
    for m in('classifier','own boxes','yolov8n'):
        h=np.stack([S[m,'test'][df,c]>A2[f'{n}_{m}']['thr'] for c,n in enumerate(OBJECTS)],1);H[m]=h;p=S[m,'test'][df].max(1);a=h.any(1)
        R['any_'+m]=dict(auc=roc_auc_score(any_,p),det=float(a[any_].mean()),far=float(a[~any_].mean()),miss=int((any_&~a).sum()),fa=int((~any_&a).sum()))
        s=np.sort(p[any_]);t=s[int(np.floor(.05*len(s)))];R['any_'+m]['far_at_95det']=float((p[~any_]>=t).mean());print(m,R['any_'+m])
    sp=json.loads(SPLIT_FILE.read_text());import torch
    X=torch.tensor(np.array([dh(r) for r in sp['train'] if r['source']=='dfire']),dtype=torch.float32).cuda();Y=torch.tensor(np.array([dh(r) for r in sp['test'] if r['source']=='dfire']),dtype=torch.float32).cuda()
    far=((256-(Y@X.T+(1-Y)@(1-X).T)).min(1).values.cpu().numpy())>20
    print('no-near-dup',far.sum());R['far_n']=int(far.sum())
    for m in H:
        ok=H[m]==L;R['nodup_'+m]=[float(ok[far,c].mean()) for c in(0,1)]+[float(ok[far].all(1).mean())];print(m,R['nodup_'+m])
    json.dump(R,open('results/analysis3.json','w'),indent=1)
    # Fig 1 architecture
    f,ax=plt.subplots(figsize=(7.2,1.95));ax.set(xlim=(0,100),ylim=(0,30));ax.axis('off')
    def box(x,y,w,h,t,fc,ec='#333',tc='black'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.8',fc=fc,ec=ec,lw=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.4,color=tc,linespacing=1.25)
    def ar(*pts,dash=False):
        for a,b in zip(pts[:-2],pts[1:-1]):ax.plot(*zip(a,b),color='#333',lw=.9,ls='--' if dash else '-')
        ax.annotate('',pts[-1],pts[-2],arrowprops=dict(arrowstyle='-|>',lw=.9,color='#333',mutation_scale=8,shrinkA=0,shrinkB=0))
    box(0,11,10,8,'Input image\n3×288×384',B,tc='white');box(13.5,11,12,8,'Stem, layers 1–2\n128×36×48','#dce6f1');box(29,11,10.5,8,'Layer 3\n256×18×24','#dce6f1');box(43,11,10.5,8,'Layer 4\n512×9×12','#dce6f1')
    ar((10,15),(13.5,15));ar((25.5,15),(29,15));ar((39.5,15),(43,15))
    ax.text(33.5,27.4,'Pretrained ResNet-18 backbone',ha='center',fontsize=8,fontweight='bold');ax.plot([13.5,53.5],[25.6,25.6],color='#666',lw=.6)
    box(60,20.5,17,8,'Classification head\nGAP, dropout 0.3, linear','#e3f0df');box(60,2,17,8,'Detection head\n1×1 reduce, concat, conv','#fbe9d7')
    ar((53.5,16.5),(56.8,16.5),(56.8,24.5),(60,24.5));ar((53.5,13.5),(56.8,13.5),(56.8,7.5),(60,7.5));ax.text(56.2,10.2,'up ×2',fontsize=6.5,ha='right')
    ar((34.25,11),(34.25,4.5),(60,4.5));ax.text(45,5.2,'skip connection',fontsize=6.5,ha='center')
    box(82,20.5,18,8,'Alarm scores (2)\nsmoke? fire?','#e3f0df');box(82,2,18,8,'2×5×18×24 grid\nthreshold + NMS → boxes','#fbe9d7');ar((77,24.5),(82,24.5));ar((77,6),(82,6))
    f.subplots_adjust(0,0,1,1);f.savefig('results/figures/arch.png');plt.close(f)
    # Fig 2 training
    h=json.load(open('outputs/history.json'));y=list(csv.DictReader(open('yolo/runs/yolov8n/results.csv' if os.path.exists('yolo/runs/yolov8n/results.csv') else 'results/yolov8n_history.csv')));y=[{k.strip():v for k,v in r.items()} for r in y];e=range(1,31)
    f,ax=plt.subplots(1,2,figsize=(3.5,1.65));ax[0].plot(e,[r['train_loss'] for r in h],color=B,label='Training');ax[0].plot(e,[r['val_loss'] for r in h],color=O,ls='--',label='Validation');ax[0].set(xlabel='Epoch\n(a)',ylabel='Dual-head loss');ax[0].legend(fontsize=7)
    ax[1].plot(e,[(r['val_ap_smoke']+r['val_ap_fire'])/2 for r in h],color=B,label='Dual-head');ax[1].plot(e,[float(r['metrics/mAP50(B)']) for r in y],color=O,ls='--',label='YOLOv8n');ax[1].set(xlabel='Epoch\n(b)',ylabel='Validation mAP@0.5',ylim=(0,.8));ax[1].legend(fontsize=7,loc='lower right');f.tight_layout(pad=.3);f.savefig('results/figures/train.png',bbox_inches='tight',pad_inches=.02);plt.close(f)
    # Fig PR
    f,ax=plt.subplots(1,2,figsize=(3.5,1.75),sharey=True)
    for c,n in((1,'Fire'),(0,'Smoke')):
        a=ax[1-c]
        for m,k,l,ls in(('net',B,'Dual-head','-'),('yolo',O,'YOLOv8n','--')):
            pr,rc,_=cur[m,c];a.plot(rc,pr,color=k,ls=ls,lw=1.2,label=f"{l} ({A['ap_'+n.lower()+'_'+m][0]:.3f})")
        a.set(xlim=(0,1),xticks=[0,.5,1],ylim=(0,1.02),xlabel=f"Recall\n({'a' if c else 'b'}) {n}");a.legend(fontsize=6.5,loc='lower left',handlelength=1.6,borderaxespad=.1)
    ax[0].set_ylabel('Precision');f.tight_layout(pad=.3);f.savefig('results/figures/pr.png');plt.close(f)
    # Fig size
    lab=['<0.1','0.1–\n0.5','0.5–\n2','2–10','>10'];f,ax=plt.subplots(1,2,figsize=(3.5,1.95),sharey=True)
    for a,n,t in((ax[0],'fire','(a) Fire'),(ax[1],'smoke','(b) Smoke')):
        x=np.arange(5)
        for d,m,k,l,ht in((-.2,'net',B,'Dual-head',''),(.2,'yolo',O,'YOLOv8n','////')):a.bar(x+d,[v[1] for v in A[f'size_{n}_{m}']],.4,color=k,hatch=ht,edgecolor='white',lw=.4,label=l)
        a.set_xticks(x,lab,fontsize=6.8);a.set_xlabel('Box area (% of image)\n'+t);a.set_ylim(0,1.0)
    ax[0].set_ylabel('Recall at IoU 0.5');ax[0].legend(fontsize=6.8,loc='upper left',handlelength=1.2,ncol=1,borderaxespad=0);f.tight_layout(pad=.3);f.savefig('results/figures/size.png');plt.close(f)
    # Fig confusion
    f,ax=plt.subplots(1,2,figsize=(3.5,1.95),sharey=True);tk=['None','Smoke','Fire','Both']
    for a,m,t in((ax[0],'classifier','(a) Dual-head classifier'),(ax[1],'yolov8n','(b) YOLOv8n boxes')):
        M=np.array(A2['cm_'+m]);N=M/M.sum(1,keepdims=True);a.imshow(N,cmap='Blues',vmin=0,vmax=1.15);a.set_xticks(range(4),tk,fontsize=7);a.set_yticks(range(4),tk,fontsize=7);a.set_xlabel('Predicted\n'+t);a.spines[:].set_visible(False);a.tick_params(length=0)
        for i in range(4):
            for j in range(4):a.text(j,i,M[i,j],ha='center',va='center',fontsize=7,color='white' if N[i,j]>.55 else 'black')
    ax[0].set_ylabel('True');f.tight_layout(pad=.3);f.savefig('results/figures/cm.png');plt.close(f)
    # Fig qualitative
    th={'net':[C.box_scores(P['net','val'],P['net','val']['known'][:,c],c)['threshold'] for c in(0,1)],'yolo':[C.box_scores(P['yolo','val'],P['yolo','val']['known'][:,c],c)['threshold'] for c in(0,1)]}
    R['box_thr']=th;json.dump(R,open('results/analysis3.json','w'),indent=1);print(th)
    from utils import iou
    def hitrate(m,i,c):
        t=P[m,'test']['truths'][i];t=t[t[:,0]==c][:,1:];d=P[m,'test']['detections'][i];d=d[(d[:,5]==c)&(d[:,4]>=th[m][c])]
        return [bool(len(d)) and iou(b,d[:,:4]).max()>=.5 for b in t],t
    cls=S['classifier','test'];yo=S['yolov8n','test'];cand={k:[] for k in 'ABCD'};idx=np.where(df)[0]
    lum=lambda i:np.asarray(Image.open(CACHE_DIR/rec[i]['path']).convert('L')).mean()
    for i in idx:
        hn,t=hitrate('net',i,1);hy,_=hitrate('yolo',i,1);ar_=(t[:,2]-t[:,0])*(t[:,3]-t[:,1])
        if len(t)==1 and ar_[0]>.12 and not hn[0] and hy[0] and cls[i,1]>.9:cand['A'].append(i)
        sn,t=hitrate('net',i,0);sy,_=hitrate('yolo',i,0);ar_=(t[:,2]-t[:,0])*(t[:,3]-t[:,1])
        if len(t)==1 and .002<ar_[0]<.05 and sn[0] and not sy[0] and yo[i,0]<A2['smoke_yolov8n']['thr'] and cls[i,0]>.9:cand['B'].append(i)
        if len(hn)>=2 and all(hn) and all(hy) and len(sn)==1 and sn[0] and sy[0]:cand['C'].append(i)
        yv=P['net','test']['labels'][i]
        if yv[1]==0 and cls[i,1]>A2['fire_classifier']['thr'] and yo[i,1]>A2['fire_yolov8n']['thr']:cand['D'].append(i)
    print({k:len(v) for k,v in cand.items()})
    for k,v in cand.items():   # contact sheets to choose from
        v=[i for i in v if lum(i)>45][:12];fg,ax=plt.subplots(3,4,figsize=(10,6))
        for a in ax.flat:a.axis('off')
        for a,i in zip(ax.flat,v):a.imshow(Image.open(CACHE_DIR/rec[i]['path']));a.set_title(str(i))
        fg.tight_layout();fg.savefig(f'results/cache/cand_{k}.png',dpi=70);plt.close(fg)
    pickle.dump((th,cand),open('results/cache/cand.pkl','wb'))
if __name__=='__main__':main()
