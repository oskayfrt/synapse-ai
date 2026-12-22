param([ValidateSet('cpu','cuda')][string]$Device='cpu',[int]$Epochs=15,[switch]$Freeze)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$runtime='.venv/Scripts/python.exe'
if(Test-Path $runtime) {
 & $runtime -c 'import torch,fastapi' 2>$null
 if($LASTEXITCODE -ne 0) {$runtime='python';$env:PYTHONPATH=Join-Path $PWD '.runtime'}
} else {$runtime='python';$env:PYTHONPATH=Join-Path $PWD '.runtime'}
$extra=@();if($Freeze){$extra+= '--freeze'}
# Primary comparison uses sensitivity-conditioned thresholds for both architectures.
& $runtime -m synapse.train --device $Device --epochs $Epochs --variants baseline @extra
if($LASTEXITCODE -ne 0){throw 'Ana deney başarısız.'}
& $runtime -m synapse.train --device $Device --epochs $Epochs --models densenet121 --variants class_weights augmentation temperature @extra
if($LASTEXITCODE -ne 0){throw 'Ablation deneyi başarısız.'}
foreach($seed in @(42,123,2026)) {
 & $runtime -m synapse.compare "datasets/balanced7200/artifacts/runs/resnet18-baseline-$seed" "datasets/balanced7200/artifacts/runs/densenet121-baseline-$seed" --out "datasets/balanced7200/artifacts/comparison-$seed.json"
 if($LASTEXITCODE -ne 0){throw 'Eşleştirilmiş karşılaştırma başarısız.'}
}
