import argparse
from .common import *
from .evaluation import paired

def compare(a,b):
    ra,rb=read(a/'result.json'),read(b/'result.json'); pa,pb=read(a/'predictions.json'),read(b/'predictions.json')
    if ra['config']['manifest_sha256']!=rb['config']['manifest_sha256'] or pa['paths']!=pb['paths'] or pa['y']!=pb['y']: raise ValueError('Unpaired test sets')
    ta=next(x for x in ra['config']['thresholds'] if x['target']==.95)['threshold']; tb=next(x for x in rb['config']['thresholds'] if x['target']==.95)['threshold']
    return dict(resnet_run=a.name,densenet_run=b.name,manifest_sha256=ra['config']['manifest_sha256'],target=.95,**paired(pa['y'],pa['probabilities'],pb['probabilities'],ta,tb,pa['groups']))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('resnet',type=Path); p.add_argument('densenet',type=Path); p.add_argument('--out',type=Path,default=ART/'comparison.json'); a=p.parse_args(); save(a.out,compare(a.resnet,a.densenet))

