param([ValidateSet('cpu','cuda')][string]$Device='cpu')
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Sanal ortam oluşturulamadı. Python 3.12 kurulumunu kontrol edin.' }
& .venv/Scripts/python.exe -m pip install --upgrade pip
if ($Device -eq 'cuda') {
 & .venv/Scripts/python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
} else {
 & .venv/Scripts/python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) { throw 'PyTorch kurulumu başarısız.' }
& .venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python bağımlılıkları kurulamadı.' }
npm ci --prefix frontend
if ($LASTEXITCODE -ne 0) { throw 'Frontend bağımlılıkları kurulamadı.' }
npm run build --prefix frontend
if ($LASTEXITCODE -ne 0) { throw 'Frontend derlenemedi.' }
Write-Host 'Hazır. Başlatmak için: .\scripts\start.ps1'
