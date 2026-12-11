"""Head comparison with no confidence floor: raw maximum cell objectness vs classifier; YOLO conf 0.001."""
import os
YOLO_W='yolo/runs/yolov8n/weights/best.pt' if os.path.exists('yolo/runs/yolov8n/weights/best.pt') else 'outputs/yolov8n_best.pt'
import sys,json,pickle;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
import numpy as np,torch
from torch.utils.data import DataLoader
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from config import *; from dataset import FireDataset,collate; from model import FireNet; import compare as C
def raw(split):
    d='cuda';m=FireNet().to(d).eval();m.load_state_dict(torch.load('outputs/best_model.pt',map_location=d,weights_only=True)['model']);a=[];b=[]
    with torch.no_grad():
        for x,*_ in DataLoader(FireDataset(split),batch_size=32,collate_fn=collate,num_workers=4):
            c,g=m(x.to(d));a.append(torch.sigmoid(c).cpu().numpy());b.append(torch.sigmoid(g.view(len(x),2,5,-1)[:,:,0]).amax(2).cpu().numpy())
    return np.concatenate(a),np.concatenate(b)
def yl(split):
    from ultralytics import YOLO
    m=YOLO(YOLO_W);p=[str(CACHE_DIR/'images'/r['path']) for r in FireDataset(split).records];o=[]
    for i in range(0,len(p),32):
        for r in m.predict(p[i:i+32],imgsz=384,conf=.001,iou=NMS_IOU,max_det=300,device=0,verbose=False):
            c=r.boxes.cls.cpu().numpy();s=r.boxes.conf.cpu().numpy();o.append([s[c==k].max(initial=0) for k in(0,1)])
    return np.array(o)
def thr(y,p):
    c=np.unique(p);c=c[np.linspace(0,len(c)-1,min(2000,len(c))).astype(int)];f=[2*((p>x)&y).sum()/max((p>x).sum()+y.sum(),1) for x in c];return float(c[int(np.argmax(f))])
def main():
    P=pickle.load(open('results/cache/preds.pkl','rb'));R={};S={}
    for s in('val','test'):
        a,b=raw(s);S['classifier',s]=a;S['own boxes',s]=b;S['yolov8n',s]=yl(s)
    df=np.array([r['source']=='dfire' for r in FireDataset('test').records])
    for c,n in enumerate(OBJECTS):
        k=P['net','val']['known'][:,c];yv=P['net','val']['labels'][k,c]>.5;y=P['net','test']['labels'][df,c]>.5;ok={}
        for m in('classifier','own boxes','yolov8n'):
            t=thr(yv,S[m,'val'][k,c]);q=S[m,'test'][df,c];h=q>t;ok[m]=h==y;o=C.yes_no_scores(y,h);o.update(thr=t,auc=roc_auc_score(y,q),f1=2*o['precision']*o['recall']/(o['precision']+o['recall']));R[f'{n}_{m}']=o;print(n,m,{a:round(b,4) for a,b in o.items()})
        for m in('own boxes','yolov8n'):
            x=int((ok['classifier']&~ok[m]).sum());z=int((~ok['classifier']&ok[m]).sum());pv=binomtest(x,x+z).pvalue;R[f'mcn_{n}_{m}']=[x,z,pv];print('   McNemar vs',m,x,z,'%.3g'%pv)
    H={m:np.stack([S[m,'test'][df,c]>R[f'{n}_{m}']['thr'] for c,n in enumerate(OBJECTS)],1) for m in('classifier','own boxes','yolov8n')}
    L=P['net','test']['labels'][df]>.5
    for m in H:
        M=np.zeros((4,4),int);np.add.at(M,(L[:,0]+2*L[:,1],H[m][:,0]+2*H[m][:,1]),1);R['cm_'+m]=M.tolist();print(m,np.trace(M)/M.sum(),M.tolist())
    rng=np.random.default_rng(0);N=df.sum()
    u=~df;print('uav fire',{m:C.yes_no_scores(P['net','test']['labels'][u,1]>.5,S[m,'test'][u,1]>R[f'fire_{m}']['thr']) for m in H})
    pickle.dump({'S':S,'df':df,'L':L},open('results/cache/scores.pkl','wb'));json.dump(R,open('results/analysis2.json','w'),indent=1)
    from thop import profile
    from ultralytics import YOLO
    x=torch.rand(1,3,288,384)
    for nm,n in(('net',FireNet().eval()),('yolo',YOLO(YOLO_W).model.float().eval())):
        print('GMACs',nm,profile(n,(x,),verbose=False)[0]/1e9)
if __name__=='__main__':main()
