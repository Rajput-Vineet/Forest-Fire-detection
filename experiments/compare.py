"""Step 3 of the comparison: score both models with the project's own metric code: same test images, same AP code,
same confidence floor (0.05), same NMS IoU (0.45), same 30 boxes per class.
Every threshold is chosen on validation and applied unchanged to test."""
import json,os,sys,time;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
import numpy as np,torch
from torch.utils.data import DataLoader
from config import *; from dataset import FireDataset,collate; from model import FireNet; from train import run_model; from evaluate import yes_no_scores,box_scores
YOLO_W='yolo/runs/yolov8n/weights/best.pt' if os.path.exists('yolo/runs/yolov8n/weights/best.pt') else 'outputs/yolov8n_best.pt'
def fire(ck,split):
    d=torch.device('cuda');m=FireNet().to(d);m.load_state_dict(torch.load(ck,map_location=d,weights_only=True)['model'])
    return run_model(m,DataLoader(FireDataset(split),batch_size=32,collate_fn=collate,num_workers=4),d)
def yolo(w,split):
    from ultralytics import YOLO
    m=YOLO(w);ds=FireDataset(split);det=[];prob=[]
    paths=[str(CACHE_DIR/'images'/r['path']) for r in ds.records]
    for i in range(0,len(paths),32):
        for r in m.predict(paths[i:i+32],imgsz=384,conf=0.05,iou=NMS_IOU,max_det=60,device=0,verbose=False):
            b=r.boxes;x=np.concatenate([b.xyxyn.cpu().numpy(),b.conf.cpu().numpy()[:,None],b.cls.cpu().numpy()[:,None]],1)
            x=np.concatenate([(lambda q:q[np.argsort(-q[:,4])][:30])(x[x[:,5]==c]) for c in (0,1)])
            det.append(x);prob.append([x[x[:,5]==c][:,4].max(initial=0) for c in (0,1)])
    tr=[np.array(r['boxes'],dtype=np.float32).reshape(-1,5) for r in ds.records]
    lab=np.array([[(t[:,0]==c).any() for c in (0,1)] for t in tr],dtype=float)
    return dict(labels=lab,probabilities=np.array(prob),known=np.array([[r['smoke_labelled'],True] for r in ds.records]),detections=det,truths=tr)
def best_f1(t,p):
    c=np.linspace(.05,.95,91)
    f=[2*((p>x)&t).sum()/max(((p>x).sum()+t.sum()),1) for x in c];return float(c[int(np.argmax(f))])
def speed(f,n=100):
    for _ in range(20):f()
    torch.cuda.synchronize();s=time.perf_counter()
    for _ in range(n):f()
    torch.cuda.synchronize();return (time.perf_counter()-s)/n*1000
def score(val,test):
    src=np.array([r['source'] for r in FireDataset('test').records]);out={}
    for c,n in enumerate(OBJECTS):
        k=val['known'][:,c]; bt=box_scores(val,k,c)['threshold']; tt=val['labels']>.5
        ct=best_f1(tt[k,c],val['probabilities'][k,c])
        for s in ('dfire','uav'):
            if s=='uav' and n=='smoke':continue
            m=src==s;o=box_scores(test,m,c,bt);o['f1']=2*o['precision']*o['recall']/max(o['precision']+o['recall'],1e-9)
            t=test['labels'][m,c]>.5;p=test['probabilities'][m,c]
            out[f'{s}_{n}']={'boxes':o,'image_at_0.5':yes_no_scores(t,p>.5),'image_at_val_threshold':yes_no_scores(t,p>ct),'image_threshold':ct}
    out['dfire_map50']=(out['dfire_smoke']['boxes']['ap50']+out['dfire_fire']['boxes']['ap50'])/2;return out
if __name__=='__main__':
    from ultralytics import YOLO
    mods={'dual_head':('f','outputs/best_model.pt'),'yolov8n':('y',YOLO_W)}
    if len(sys.argv)>1: mods={'yolotest':('y',sys.argv[1])}
    R={}
    for n,(k,w) in mods.items():
        g=fire if k=='f' else yolo; R[n]=score(g(w,'val'),g(w,'test'))
        x=torch.rand(1,3,288,384).cuda()
        net=FireNet().cuda().eval() if k=='f' else YOLO(w).model.cuda().float().eval()
        R[n]['params']=sum(p.numel() for p in net.parameters())
        with torch.no_grad(): R[n]['forward_ms_gpu']=speed(lambda:net(x))
    json.dump(R,open('results/comparison_test.json' if len(sys.argv)>1 else 'results/comparison.json','w'),indent=1)
    for n,r in R.items():
        print('\n==',n,'params',r['params'],'forward ms %.1f'%r['forward_ms_gpu'],'D-Fire mAP50 %.4f'%r['dfire_map50'])
        for k,v in r.items():
            if isinstance(v,dict):print(f"  {k:12} AP50 {v['boxes']['ap50']:.4f} P {v['boxes']['precision']:.3f} R {v['boxes']['recall']:.3f} | image acc@.5 {v['image_at_0.5']['accuracy']:.4f} R {v['image_at_0.5']['recall']:.4f} | acc@val-thr {v['image_at_val_threshold']['accuracy']:.4f} P {v['image_at_val_threshold']['precision']:.4f} R {v['image_at_val_threshold']['recall']:.4f}")
