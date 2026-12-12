param(
    [switch]$Verificar,
    [string]$Topico = '1051399',
    [ValidateSet(64, 128, 192, 256)]
    [int]$Tamanho = 128,
    [ValidateSet('dl19', 'dl20')]
    [string]$Colecao = 'dl20',
    [switch]$NormalizarLoteEfetivo
)

$ErrorActionPreference = 'Stop'

$venv = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) '.venv'
$python = Join-Path $venv 'Scripts/python.exe'
$cudaPackages = Join-Path $venv 'cuda-cu126'
if (-not (Test-Path -LiteralPath (Join-Path $cudaPackages 'torch/__init__.py'))) {
    throw 'PyTorch com CUDA ainda precisa ser instalado em .venv/cuda-cu126.'
}

$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $cudaPackages
    if ($Verificar) {
        & $python -X utf8 -c 'import torch; print(torch.__version__); assert torch.cuda.is_available(), "CUDA indisponivel"; print(torch.cuda.get_device_name(0)); print((torch.ones(1, device="cuda") + 1).item())'
    }
    else {
        $extraArgs = @()
        if ($NormalizarLoteEfetivo) { $extraArgs += '--normalizar-lote-efetivo' }
        & $python -X utf8 (Join-Path $PSScriptRoot 'treinar_dl20.py') --topico $Topico --tamanho $Tamanho --colecao $Colecao --exigir-cuda @extraArgs
    }
    exit $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $previousPythonPath
}
