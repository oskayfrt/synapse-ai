"""Local API. Uploads are processed in memory; no image archive."""
import hashlib,base64,io,os,threading,time,warnings
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,UnidentifiedImageError
from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from .common import *
app=FastAPI(title='Synapse AI',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['*'])
Image.MAX_IMAGE_PIXELS=16_000_000
LOCK=threading.Lock(); CACHE={}
# Fifth percentile of the top-two gap on 345 threshold images, keyed by weights.
MARGIN_LIMITS = {
    "f48a000cc61766ce6714462091cc9eae98e98f58e9804e4c02010a00a5164fbe": 0.9076756238937378,
    "be862bb98b399453a5222a51ee455ff3075ea5e37429e20f05231ec9b112b62c": 0.8779454231262207
}

def low_margin(scores, cutoff):
    if cutoff is None:
        return None
    ranked=sorted(scores,reverse=True)
    return bool(ranked[0]-ranked[1] <= cutoff)

def available():
    result=[]
    for name in ['resnet18','densenet121']:
        pointer=ART/f'{name}.json'; info=dict(name=name,available=False,message='Veri seti hazır. Analiz için Colab eğitimi tamamlanıp model yüklenmeli.')
        if pointer.exists():
            try:
                ref=read(pointer); path=(ART/ref['checkpoint']).resolve()
                if not path.is_relative_to((ART/'runs').resolve()): raise ValueError('Checkpoint must be under artifacts/runs')
                if not path.is_file(): raise ValueError('Checkpoint missing')
                info.update(available=True,checkpoint=str(path),version=ref['version'])
            except (ValueError,KeyError,OSError) as e: info['message']=str(e)
        result.append(info)
    return result

def encode(im):
    b=io.BytesIO(); im.save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()

def decision(probabilities, threshold):
    p=np.asarray(probabilities,dtype=float)
    if p.shape!=(4,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,atol=1e-5):
        raise ValueError('Invalid model probabilities')
    if threshold is None or not 0<=threshold<=1:
        raise ValueError('A validated tumor threshold is required')
    positive=bool(1-p[2]>=threshold)
    tumor_indices=[0,1,3]
    index=tumor_indices[int(np.argmax(p[tumor_indices]))] if positive else 2
    return dict(predicted_class=CLASSES[index],tumor_positive=positive,
                tumor_subtype=CLASSES[index] if positive else None,
                raw_predicted_class=CLASSES[int(p.argmax())])
async def image(file):
    limit=int(os.getenv('SYNAPSE_MAX_UPLOAD_MB','10'))*1024*1024
    raw=await file.read(limit+1)
    await file.close()
    if len(raw)>limit: raise HTTPException(413,'Dosya boyutu sınırı aşıldı.')
    if Path(file.filename or '').suffix.lower() not in ['.jpg','.jpeg','.png']: raise HTTPException(415,'Yalnızca JPG, JPEG ve PNG kabul edilir.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as src:
                if src.format not in ['JPEG','PNG']: raise ValueError('Invalid image format')
                src.verify()
            with Image.open(io.BytesIO(raw)) as src:
                src.load(); im=ImageOps.exif_transpose(src).convert('RGB')
                if min(im.size)<32: raise ValueError('Image too small')
        return im
    except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError,Image.DecompressionBombWarning): raise HTTPException(422,'Görüntü bozuk, çok küçük veya güvenli piksel sınırını aşıyor.')

def standard_input(im):
    from .models import crop
    return crop(im).resize((224,224), Image.Resampling.BILINEAR)

def analyze(im):
    import torch
    from .models import build,transform,gradcam
    original=standard_input(im)
    if np.ptp(np.asarray(original.convert('L'))) == 0:
        raise HTTPException(422,'Görüntü tek tonda. Farklı bir MR kesiti seçin.')
    device=torch.device(os.getenv('SYNAPSE_DEVICE','cpu')); outputs=[]; started=time.perf_counter()
    with LOCK:
        for info in available():
            if not info['available']: outputs.append(info); continue
            try:
                path=Path(info['checkpoint']); key=(str(path),path.stat().st_mtime_ns,str(device))
                if key not in CACHE:
                    ck=torch.load(path,map_location='cpu',weights_only=True)
                    if not ck.get('trained') or ck.get('smoke') or ck['config']['classes']!=CLASSES: raise ValueError('Checkpoint is not a validated training artifact')
                    model=build(info['name'],False).to(device); model.load_state_dict(ck['state_dict']); model.eval()
                    for stale in list(CACHE):
                        if stale[0]==key[0] or len(CACHE)>=2: CACHE.pop(stale)
                    cutoff=ck['config'].get('margin_cutoff')
                    if cutoff is None:
                        cutoff=MARGIN_LIMITS.get(hashlib.sha256(path.read_bytes()).hexdigest())
                    CACHE[key]=(model,ck['config'],cutoff)
                model,config,cutoff=CACHE[key]; x=transform(prepared=True)(original).unsqueeze(0).to(device); t=time.perf_counter()
                with torch.no_grad(): p=(model(x)/config['temperature']).softmax(1)[0].cpu().numpy()
                target=next(t for t in config['thresholds'] if t['target']==.95)
                verdict=decision(p,target['threshold']); ix=CLASSES.index(verdict['raw_predicted_class'])
                cam=gradcam(model,x,info['name'],ix)
                heat=np.stack([cam,np.maximum(0,1-abs(cam-.5)*2),1-cam],axis=2)
                overlay=Image.fromarray(np.uint8(.55*np.asarray(original)+.45*heat*255))
                outputs.append(info|verdict|dict(uncertain=low_margin(p,cutoff),heatmap_class=CLASSES[ix],probabilities={c:float(v) for c,v in zip(CLASSES,p)},temperature=config['temperature'],
                    tumor_probability=float(1-p[2]),threshold=target['threshold'],
                    milliseconds=(time.perf_counter()-t)*1000,heatmap=encode(overlay),aligned_original=encode(original)))
            except Exception as e:
                import logging
                logging.getLogger(__name__).exception('Model inference failed')
                outputs.append(info|dict(available=False,message='Model yüklenemedi veya analiz başarısız. Sunucu günlüğünü inceleyin.'))
    return dict(models=outputs,seconds=time.perf_counter()-started,notice='Yalnızca eğitim ve araştırma. Klinik tanı değildir. Olasılık tıbbi kesinlik değildir. Dağılım dışı performans bilinmiyor. Grad-CAM segmentasyon değildir.')

@app.get('/api/health')
def health(): return dict(status='ok',models=available())
@app.get('/api/dashboard')
def dashboard():
    audit=read(ART/'audit.json') if (ART/'audit.json').exists() else None
    if audit: audit={k:v for k,v in audit.items() if k not in ['rows','conflicting_groups']}
    runs=[read(p) for p in sorted((ART/'runs').glob('*/result.json'))] if (ART/'runs').exists() else []
    return dict(audit=audit,runs=runs,models=available(),split={k:len(v) for k,v in read(ART/'manifest.json')['parts'].items()} if (ART/'manifest.json').exists() else None,
                comparison=([read(p) for p in sorted(ART.glob('comparison*.json'))] or None))
@app.post('/api/analyze')
async def predict(file:UploadFile):
    im=await image(file)
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(analyze,im)
@app.post('/api/report')
async def report(file:UploadFile):
    im=await image(file)
    from starlette.concurrency import run_in_threadpool
    result=await run_in_threadpool(analyze,im)
    return Response(pdf(result,im),media_type='application/pdf',headers={'Content-Disposition':'attachment; filename=synapse-report.pdf'})

def pdf(result,im):
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    font_path=Path('C:/Windows/Fonts/arial.ttf')
    font='Helvetica'; bold='Helvetica-Bold'
    if font_path.exists():
        if 'Synapse' not in pdfmetrics.getRegisteredFontNames(): pdfmetrics.registerFont(TTFont('Synapse',str(font_path)))
        font=bold='Synapse'
    b=io.BytesIO(); c=canvas.Canvas(b,pagesize=(595,842)); c.setTitle('Synapse AI Araştırma Raporu')
    c.setFont(bold,21); c.drawString(44,792,'Synapse AI | Araştırma Raporu'); c.setFont(font,10)
    c.drawString(44,765,'Yalnızca araştırma içindir. Klinik tanı veya tedavi için kullanılamaz.'); thumb=im.copy(); thumb.thumbnail((180,180)); c.drawImage(ImageReader(thumb),44,552,width=180,height=180,preserveAspectRatio=True)
    y=520
    for model in result['models']:
        c.setFont(bold,13); c.drawString(44,y,model['name']); y-=22; c.setFont(font,10)
        lines=['Model kullanılamıyor. Tahmin üretilmedi.']
        if model['available']:
            top=model['raw_predicted_class']
            names=dict(glioma='Glioma',meningioma='Meningioma',pituitary='Hipofiz tümörü',notumor='Tümör yok')
            scores={k:f"%{v*100:.1f}".replace('.',',') for k,v in model['probabilities'].items()}
            lines=[f"En yüksek model skoru: {names[top]} {scores[top]}",
                   f"Version: {model['version']} | Time: {model['milliseconds']:.1f} ms | Temperature: {model['temperature']:.3f}"]
            if model.get('uncertain'):
                lines.insert(0,'Belirsiz sınıflandırma. İlk iki skor arasındaki fark referans grubuna göre düşük.')
            lines.extend(f'{names[k]}: {v}' for k,v in scores.items())
        for line in lines: c.drawString(44,y,line); y-=16
        y-=18
    c.drawString(44,82,'Skorlar kişisel hastalık olasılığını göstermez. Dağılım dışı performans bilinmiyor.'); c.drawString(44,66,'Grad-CAM bir atıf haritasıdır; doğrulanmış tümör segmentasyonu değildir.'); c.save(); return b.getvalue()
if (ROOT/'frontend/dist').exists(): app.mount('/',StaticFiles(directory=ROOT/'frontend/dist',html=True),name='web')
