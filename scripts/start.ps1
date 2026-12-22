param(
 [ValidateSet('cpu','cuda')][string]$Device='cpu',
 [ValidateSet('auto','legacy','balanced7200')][string]$Dataset='auto',
 [ValidateRange(1,65535)][int]$Port=8000
)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:SYNAPSE_DEVICE=$Device
$newArtifacts=Join-Path $PWD 'datasets/balanced7200/artifacts'
if($Dataset -eq 'auto') {
 if((Test-Path "$newArtifacts/resnet18.json") -and (Test-Path "$newArtifacts/densenet121.json")) {$Dataset='balanced7200'}
 else {$Dataset='legacy'}
}
if($Dataset -eq 'balanced7200') {
 if(-not (Test-Path "$newArtifacts/manifest.json")) {throw 'Yeni veri manifesti bulunamadı.'}
 $env:SYNAPSE_ARTIFACTS=$newArtifacts
 $env:SYNAPSE_DATA=Join-Path $PWD 'datasets/balanced7200/images'
} else {
 $env:SYNAPSE_ARTIFACTS=Join-Path $PWD 'artifacts'
 $env:SYNAPSE_DATA=Join-Path $PWD 'MRI-Brain-Tumor-Detection-main/mri-images'
}
Write-Host "Veri bağlamı: $Dataset | http://127.0.0.1:$Port"
if(Test-Path '.venv/Scripts/python.exe') {
 $runtime=Join-Path $PWD '.venv/Scripts/python.exe'
 # Verify incomplete venv from failed ensurepip is not selected.
 & $runtime -c 'import fastapi, torch' 2>$null
 if($LASTEXITCODE -ne 0) {$runtime='python';$env:PYTHONPATH=Join-Path $PWD '.runtime'}
} else {$runtime='python';if(Test-Path '.runtime'){$env:PYTHONPATH=Join-Path $PWD '.runtime'}}
if($runtime -eq 'python' -and -not (Get-Command python -ErrorAction SilentlyContinue)) {
 $installedPython=Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'
 if(Test-Path $installedPython) {$runtime=$installedPython}
 else {throw 'Python bulunamadı. Python 3.12 kurulumu ve PATH ayarını kontrol edin.'}
}
& $runtime -m uvicorn synapse.api:app --host 127.0.0.1 --port $Port

