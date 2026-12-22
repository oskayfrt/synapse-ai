from pathlib import Path
import json
import os
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('SYNAPSE_DATA', str(ROOT / 'MRI-Brain-Tumor-Detection-main' / 'mri-images')))
ART = Path(os.environ.get('SYNAPSE_ARTIFACTS', str(ROOT / 'artifacts')))
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
