"""Build a separate validation-only Colab experiment from the 7200 package."""
import json
from pathlib import Path
from zipfile import ZipFile

out = Path(__file__).resolve().parent
root = out.parents[1]
nb = json.loads((out/'Synapse_AI_7200.ipynb').read_text(encoding='utf8'))
cells = nb['cells'][:11]
nb['cells'] = cells
for c in cells:
    s = ''.join(c['source']).replace('synapse-7200-data.zip','synapse-v2-data.zip')
    s = s.replace('synapse-balanced7200-v1','synapse-balanced7200-v2').replace('/content/synapse_7200','/content/synapse_v2')
    c['source'] = s.splitlines(True)
cells[0]['source']=['# Synapse AI V2 • Dayanıklılık deneyi\n',
    'T4 GPU seçin. Sırayla çalıştırın. Yalnızca synapse-v2-data.zip yükleyin. Drive üzerinde ayrı bir deney açılır.\n',
    'Hasta düzeyinde ayrım doğrulanmadı. Bu araştırma deneyi klinik tanı için kullanılamaz. Son test çalıştırılmaz.']
cells[6]['source']=['## Eğitim\n','Üç mimari, üç başlangıç tohumu. En fazla 40 epoch. Seçim kaybı 6 epoch iyileşmezse durur. Bağlantı kesilirse aynı paketle yeniden çalıştırın. Önce 42 tamamlanır.']
cells[7]['source']="""MODELS=['resnet18','densenet121','efficientnet_b3']
SEEDS=[42,123,2026]
EPOCHS=40
BATCH_SIZE=16
FREEZE=False
VARIANTS=['robust']
""".splitlines(True)
cells[9]['source']=['## Seçim grubunda tekil ve ortalama skorlar\n','Doğruluk ve makro F1 yalnızca model karşılaştırması içindir. Bağımsız başarı tahmini değildir. Ağırlıklar Drive üzerinde kalır.']
cells[10]['source']="""import json, numpy as np
from sklearn.metrics import f1_score
def summary(name, y, p):
    pred=p.argmax(axis=1)
    print(name, 'doğruluk', round(float((pred==y).mean()),4), 'makro F1', round(f1_score(y,pred,average='macro'),4))
records=[]
for seed in SEEDS:
    predictions=[]
    for name in MODELS:
        folder=ARTIFACTS/'runs'/f'{name}-robust-{seed}'
        data=json.loads((folder/'selection.json').read_text())
        if records: assert data['y']==records[0]['y']
        records.append(data)
        y=np.asarray(data['y'])
        p=np.asarray(data['probabilities'])
        assert p.shape==(len(y),4) and np.allclose(p.sum(1),1)
        predictions.append(p)
        summary(folder.name,y,p)
    summary(f'Ortalama {seed}',y,np.mean(predictions,axis=0))
summary('Tüm koşuların ortalaması',y,np.mean([r['probabilities'] for r in records],axis=0))
report=ARTIFACTS.parent/'synapse-v2-validation.zip'
with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
    for path in (ARTIFACTS/'runs').glob('*/*.json'):
        if path.name in ['result.json','selection.json']:
            z.write(path,path.relative_to(ARTIFACTS))
files.download(str(report))
""".splitlines(True)
for i,c in enumerate(cells):
    if c['cell_type']=='code':
        compile(''.join(c['source']),str(i),'exec')
with ZipFile(out/'synapse-7200-data.zip') as old, ZipFile(out/'synapse-v2-data.zip','w') as new:
    for key in old.namelist():
        if not key.startswith('synapse/'):
            new.writestr(key,old.read(key))
    for path in (root/'synapse').glob('*.py'):
        new.write(path,'synapse/'+path.name)
with ZipFile(out/'synapse-v2-data.zip') as z:
    assert z.testzip() is None
    assert sum(k.startswith('datasets/') for k in z.namelist())==7200
(out/'Synapse_AI_V2.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
