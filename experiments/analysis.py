import sys,json,pickle,time;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
import os
YOLO_W='yolo/runs/yolov8n/weights/best.pt' if os.path.exists('yolo/runs/yolov8n/weights/best.pt') else 'outputs/yolov8n_best.pt'
import numpy as np,torch
from PIL import Image
from scipy.stats import binomtest
from config import *; from dataset import FireDataset; from model import FireNet; from utils import iou,average_precision,only_class
import compare as C
def main():
    P={}
    for n,g,w in(('net',C.fire,'outputs/best_model.pt'),('yolo',C.yolo,YOLO_W)):
        for s in('val','test'): P[n,s]=g(w,s)
    for s in('val','test'):  # image score taken from OUR detection head instead of our classifier
        q=dict(P['net',s]); q['probabilities']=np.array([[d[d[:,5]==c][:,4].max(initial=0) for c in(0,1)] for d in q['detections']]); P['nethead',s]=q
    pickle.dump(P,open('results/cache/preds.pkl','wb'))
    rec=FireDataset('test').records; src=np.array([r['source'] for r in rec]); df=src=='dfire'; R={}
    E={}; thr={}
    from sklearn.metrics import roc_auc_score,average_precision_score
    print('== IMAGE LEVEL (D-Fire)')
    for c,name in enumerate(OBJECTS):
        for n in('net','nethead','yolo'):
            v=P[n,'val'];k=v['known'][:,c];t=C.best_f1(v['labels'][k,c]>.5,v['probabilities'][k,c]);thr[n,c]=t
            y=P[n,'test']['labels'][df,c]>.5;p=P[n,'test']['probabilities'][df,c];h=p>t;E[n,c]=h==y
            o=C.yes_no_scores(y,h);o.update(thr=t,auc=roc_auc_score(y,p),f1=2*o['precision']*o['recall']/(o['precision']+o['recall']));R[f'img_{name}_{n}']=o;print(name,n,{a:round(b,4) for a,b in o.items()})
        h=(P['net','test']['probabilities'][df,c]>thr['net',c]);
        bt=C.box_scores(P['net','val'],P['net','val']['known'][:,c],c)['threshold']
        either=h|(P['nethead','test']['probabilities'][df,c]>=bt);y=P['net','test']['labels'][df,c]>.5
        R[f'img_{name}_either']=C.yes_no_scores(y,either);E['either',c]=either==y;print(name,'EITHER',R[f'img_{name}_either'])
        for a,b in(('net','nethead'),('net','yolo'),('net','either')):
            x=int((E[a,c]&~E[b,c]).sum());z=int((~E[a,c]&E[b,c]).sum());pv=binomtest(x,x+z).pvalue if x+z else 1;R[f'mcnemar_{name}_{a}_{b}']=[x,z,pv];print('   McNemar',a,b,x,z,'p=%.3g'%pv)
    cm={}
    for n in('net','yolo'):
        M=np.zeros((4,4),int);L=P[n,'test']['labels'][df]>.5;H=np.stack([P[n,'test']['probabilities'][df,c]>thr[n,c] for c in(0,1)],1)
        np.add.at(M,(L[:,0]+2*L[:,1],H[:,0]+2*H[:,1]),1);cm[n]=M.tolist();print(n,'4cat',np.trace(M)/M.sum(),M.tolist())
    R['cm']=cm
    print('== BOXES: bootstrap over images'); rng=np.random.default_rng(0);B=rng.multinomial(df.sum(),np.ones(df.sum())/df.sum(),size=1000)
    boots={};curves={}
    for n in('net','yolo'):
        for c,name in enumerate(OBJECTS):
            d,t=only_class(P[n,'test']['detections'],P[n,'test']['truths'],c);d=[x for x,k in zip(d,df) if k];t=[x for x,k in zip(t,df) if k]
            ap,pr,rc,sc=average_precision(d,t);curves[n,c]=(pr,rc,sc)
            ent=sorted(((x[4],i,x[:4]) for i,z in enumerate(d) for x in z),key=lambda e:-e[0]);m=[np.zeros(len(x),bool) for x in t];hit=np.zeros(len(ent));ii=np.array([e[1] for e in ent])
            for k,(_,i,b) in enumerate(ent):
                if len(t[i]):
                    o=iou(b,t[i]);j=o.argmax()
                    if o[j]>=.5 and not m[i][j]:m[i][j]=True;hit[k]=1
            nt=np.array([len(x) for x in t])
            def apw(w):
                ww=w[ii];tp=np.cumsum(hit*ww);al=np.cumsum(ww);p=np.r_[0,tp/np.maximum(al,1),0];r=np.r_[0,tp/(w@nt),1];p=np.maximum.accumulate(p[::-1])[::-1];return float(((r[1:]-r[:-1])*p[1:]).sum())
            boots[n,c]=np.array([apw(w) for w in B]);print(name,n,'AP %.4f'%ap,'check %.4f'%apw(np.ones(len(t))),np.percentile(boots[n,c],[2.5,97.5]).round(4));R[f'ap_{name}_{n}']=[ap,*np.percentile(boots[n,c],[2.5,97.5])]
    mp={n:(boots[n,0]+boots[n,1])/2 for n in('net','yolo')}
    for n in mp:R['map_'+n]=np.percentile(mp[n],[2.5,97.5]).tolist();print('mAP',n,R['map_'+n])
    R['map_diff']=np.percentile(mp['yolo']-mp['net'],[2.5,97.5]).tolist();print('diff',R['map_diff'])
    pickle.dump(curves,open('results/cache/curves.pkl','wb'))
    print('== RECALL BY SIZE (area share)'); edges=[0,.001,.005,.02,.1,1.01]
    for c,name in enumerate(OBJECTS):
        for n in('net','yolo'):
            bt=C.box_scores(P[n,'val'],P[n,'val']['known'][:,c],c)['threshold'];ar=[];ok=[]
            d,t=only_class(P[n,'test']['detections'],P[n,'test']['truths'],c)
            for x,y,k in zip(d,t,df):
                if not k or not len(y):continue
                m=np.zeros(len(y),bool);x=x[x[:,4]>=bt]
                for b in x[np.argsort(-x[:,4])]:
                    o=iou(b[:4],y);j=o.argmax()
                    if o[j]>=.5:m[j]=True
                ar+=list((y[:,2]-y[:,0])*(y[:,3]-y[:,1]));ok+=list(m)
            ar=np.array(ar);ok=np.array(ok);out=[(int(((ar>=a)&(ar<b)).sum()),float(ok[(ar>=a)&(ar<b)].mean())) for a,b in zip(edges,edges[1:])];R[f'size_{name}_{n}']=out;print(name,n,'thr %.3f'%bt,[(a,round(b,3)) for a,b in out],'median area %.4f'%np.median(ar))
    print('== GRID COLLISIONS')
    for s in('train','test'):
        for c,name in enumerate(OBJECTS):
            lost=tot=0
            for r in json.loads(SPLIT_FILE.read_text())[s]:
                if r['source']!='dfire':continue
                cells=[(min(int((b[1]+b[3])/2*GRID_W),GRID_W-1),min(int((b[2]+b[4])/2*GRID_H),GRID_H-1)) for b in r['boxes'] if b[0]==c];tot+=len(cells);lost+=len(cells)-len(set(cells))
            R[f'coll_{s}_{name}']=[lost,tot];print(s,name,lost,tot,'%.2f%%'%(100*lost/tot))
    print('== NEAR DUPLICATES train->test (D-Fire, 256-bit dHash)')
    sp=json.loads(SPLIT_FILE.read_text())
    def dh(r):
        a=np.asarray(Image.open(CACHE_DIR/r['path']).convert('L').resize((17,16),Image.BILINEAR)).astype(int);return np.packbits(a[:,1:]>a[:,:-1])
    tr=np.array([dh(r) for r in sp['train'] if r['source']=='dfire']);te=np.array([dh(r) for r in sp['test'] if r['source']=='dfire'])
    X=torch.tensor(np.unpackbits(tr,axis=1),dtype=torch.float32).cuda();Y=torch.tensor(np.unpackbits(te,axis=1),dtype=torch.float32).cuda()
    mind=(256-(Y@X.T+(1-Y)@(1-X).T)).min(1).values.cpu().numpy();R['dup']={t:int((mind<=t).sum()) for t in(0,5,10,20,30)};print(R['dup'],'of',len(te));far=mind>20
    for c,name in enumerate(OBJECTS):
        for n in('net','yolo'):print('  acc on test images with no near-duplicate',name,n,round(E[n,c][far].mean(),4),int(far.sum()));R[f'nodup_{name}_{n}']=float(E[n,c][far].mean())
    R['nodup_n']=int(far.sum())
    for n in('net','yolo'):
        q={k:[x for x,m in zip(P[n,'test'][k],df) if m] for k in('detections','truths')};f=[average_precision(*only_class([x for x,m in zip(q['detections'],far) if m],[x for x,m in zip(q['truths'],far) if m],c))[0] for c in(0,1)];R[f'nodup_ap_{n}']=f;print('  AP nodup',n,f)
    from ultralytics import YOLO
    x=torch.rand(1,3,288,384).cuda();ym=YOLO(YOLO_W).model.float();ym=ym.fuse().cuda().eval();fm=FireNet().cuda().eval()
    with torch.no_grad():
        for rep in range(3):
            a,b=C.speed(lambda:fm(x),300),C.speed(lambda:ym(x),300);R.setdefault('speed',[]).append([a,b]);print('forward ms net/yolo',a,b)
    json.dump(R,open('results/analysis.json','w'),indent=1)
if __name__=='__main__':main()
