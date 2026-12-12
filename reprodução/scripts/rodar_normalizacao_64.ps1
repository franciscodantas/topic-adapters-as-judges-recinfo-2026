$ErrorActionPreference = 'Stop'

$folder = Split-Path -Parent $PSScriptRoot
$predictions = Join-Path $folder 'predicoes/treinos'
$logs = Join-Path $folder 'logs'
$python = Join-Path (Split-Path -Parent $folder) '.venv/Scripts/python.exe'
$training = Join-Path $PSScriptRoot 'treinar_dl20.py'
$launcher = Join-Path $PSScriptRoot 'treinar_dl20_cuda.ps1'

$dl20Lock = [IO.File]::Open((Join-Path $logs '.figura3-dl20.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $dl19Lock = [IO.File]::Open((Join-Path $logs '.figura3-dl19.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    try {
        $env:HF_HUB_OFFLINE = '1'
        foreach ($collection in 'dl19', 'dl20') {
            $expected = if ($collection -eq 'dl19') { 29 } else { 28 }
            $topics = @(& $python -X utf8 $training --colecao $collection --listar-topicos)
            if ($LASTEXITCODE -ne 0 -or $topics.Count -ne $expected -or ($topics -notmatch '^\d+$')) {
                throw "Falha ao carregar os topicos de $collection."
            }

            $directory = Join-Path $predictions "outputs_${collection}_64_normalizacao_lote"
            $completed = @(
                if (Test-Path -LiteralPath $directory) {
                    Get-ChildItem -LiteralPath $directory -Recurse -File -Filter 'metrics.json' |
                        ForEach-Object {
                            $metrics = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
                            if ($metrics.loss_normalization -eq 'effective_batch_weight_sum' -and
                                $metrics.reference_split_verified -and $metrics.requested_train_size -eq 64) {
                                $metrics.query_id
                            }
                        }
                }
            )
            foreach ($topic in $topics) {
                if ($completed -contains $topic) {
                    Write-Output "Reaproveitando $collection/$topic, ja concluido."
                    continue
                }
                Write-Output "$(Get-Date -Format s) $collection/${topic}: iniciando treino de 64."
                & $launcher -Colecao $collection -Topico $topic -Tamanho 64 -NormalizarLoteEfetivo
                if ($LASTEXITCODE -ne 0) { throw "Falha no treino de $collection/$topic." }
            }
            Write-Output "$collection concluido: $expected topicos com normalizacao por lote efetivo."
        }
        Write-Output 'Fila de normalizacao de 64 concluida.'
    }
    finally {
        $dl19Lock.Dispose()
    }
}
finally {
    $dl20Lock.Dispose()
}
