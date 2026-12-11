param([Parameter(Mandatory=$true)][string]$Archive)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$runtime='python'
if(Test-Path '.venv/Scripts/python.exe') {$runtime=Join-Path $PWD '.venv/Scripts/python.exe'}
elseif(Test-Path '.runtime') {$env:PYTHONPATH=Join-Path $PWD '.runtime'}
& $runtime -m synapse.colab import $Archive
if($LASTEXITCODE -ne 0){throw 'Model paketi yüklenemedi. Yukarıdaki açıklamayı kontrol edin.'}
Write-Host 'Modeller hazır. Açık sunucuyu bir kez kapatıp .\scripts\start.ps1 ile yeniden başlatın.'
