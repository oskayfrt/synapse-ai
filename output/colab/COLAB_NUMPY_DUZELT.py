# Colab'da yeni bir kod hücresine bu dosyanın TAMAMINI yapıştırın.
# Drive dosyaları silinmez. Paketler yalnız /content/synapse_clean_packages içine kurulur.
import os, sys, subprocess
from pathlib import Path

PROJECT = Path('/content/synapse_ai')
ARTIFACTS = Path('/content/drive/MyDrive/SynapseAI/synapse-v1/artifacts')
CLEAN = '/content/synapse_clean_packages'
if not (PROJECT / 'synapse/train.py').exists():
    raise FileNotFoundError('Yüklenen veri paketi bu oturumda bulunamadı.')
if not (ARTIFACTS / 'manifest.json').exists():
    raise FileNotFoundError('Drive bağlantısı ve manifest bulunamadı. Drive hücresini önce çalıştırın.')

subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '--quiet', '--upgrade',
    '--target', CLEAN, '--only-binary=:all:',
    'numpy==2.2.6', 'scipy==1.15.3', 'scikit-learn==1.6.1', 'pillow==11.2.1'
])
os.environ['PYTHONPATH'] = os.pathsep.join([CLEAN, str(PROJECT)])
os.environ['SYNAPSE_ARTIFACTS'] = str(ARTIFACTS)
os.environ['TORCH_HOME'] = '/content/synapse_torch_cache'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.chdir(PROJECT)

subprocess.run([sys.executable, '-c',
    'import numpy, torch; '
    'print("Temiz NumPy:", numpy.__version__, numpy.__file__); '
    'assert torch.cuda.is_available(), "GPU seçilmeli"; '
    'print("GPU:", torch.cuda.get_device_name(0)); '
    'from synapse.train import verify_manifest; '
    'm=verify_manifest(); '
    'print({k:len(v) for k,v in m["parts"].items()}); '
    'print("ORTAM HAZIR - Veri doğrulandı.")'
], check=True, cwd=PROJECT)
