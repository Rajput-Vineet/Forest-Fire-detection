import sys
from pathlib import Path
from ultralytics import YOLO, settings
settings.update({'sync':False})
if __name__=='__main__':
    a=dict(data='yolo/data.yaml',imgsz=384,batch=32,epochs=30,patience=0,seed=42,workers=4,project=str(Path('yolo/runs').resolve()),device=0,exist_ok=True,plots=False)
    if 'smoke' in sys.argv: a.update(epochs=1,fraction=0.02,name='smoketest')
    else: a.update(name='yolov8n')
    YOLO('yolov8n.pt').train(**a)
