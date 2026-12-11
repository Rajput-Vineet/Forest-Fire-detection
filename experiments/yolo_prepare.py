"""Write YOLO labels and image lists for EXACTLY the images and boxes in splits.json."""
import json,sys;sys.path.insert(0,'src');sys.path.insert(0,'experiments')
from config import *
Y=ROOT/'yolo'; Y.mkdir(exist_ok=True); sp=json.loads(SPLIT_FILE.read_text())
for s,rs in sp.items():
    (CACHE_DIR/'images'/s).mkdir(parents=True,exist_ok=True);(CACHE_DIR/'labels'/s).mkdir(parents=True,exist_ok=True);names=[]
    for r in rs:
        src=CACHE_DIR/r['path'];dst=CACHE_DIR/'images'/r['path']
        if not dst.exists(): dst.hardlink_to(src)
        (CACHE_DIR/'labels'/r['path']).with_suffix('.txt').write_text(''.join(f"{int(c)} {(a+x)/2:.6f} {(b+y)/2:.6f} {x-a:.6f} {y-b:.6f}\n" for c,a,b,x,y in r['boxes']))
        names.append(dst.as_posix())
    (Y/f'{s}.txt').write_text('\n'.join(names))
(Y/'data.yaml').write_text(f"path: {Y.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: {{0: smoke, 1: fire}}\n")
