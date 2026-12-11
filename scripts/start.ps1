param([ValidateSet('cpu','cuda')][string]$Device='cpu')
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:SYNAPSE_DEVICE=$Device
if(Test-Path '.venv/Scripts/python.exe') {
 $runtime=Join-Path $PWD '.venv/Scripts/python.exe'
 # Verify incomplete venv from failed ensurepip is not selected.
 & $runtime -c 'import fastapi, torch' 2>$null
 if($LASTEXITCODE -ne 0) {$runtime='python';$env:PYTHONPATH=Join-Path $PWD '.runtime'}
} else {$runtime='python';if(Test-Path '.runtime'){$env:PYTHONPATH=Join-Path $PWD '.runtime'}}
& $runtime -m uvicorn synapse.api:app --host 127.0.0.1 --port 8000

