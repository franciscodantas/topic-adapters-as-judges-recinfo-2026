$ErrorActionPreference = 'Stop'

$folder = Split-Path -Parent $PSScriptRoot
$predictions = Join-Path $folder 'predicoes/treinos'
$logs = Join-Path $folder 'logs'
$figures = Join-Path $folder 'resultados/figura3'
$python = Join-Path (Split-Path -Parent $folder) '.venv/Scripts/python.exe'
$training = Join-Path $PSScriptRoot 'treinar_dl20.py'
$launcher = Join-Path $PSScriptRoot 'treinar_dl20_cuda.ps1'

function Get-CompletedRuns([int]$Size) {
    $directory = Join-Path $predictions "outputs_dl20_$Size"
    if (Test-Path -LiteralPath $directory) {
        Get-ChildItem -LiteralPath $directory -Recurse -File -Filter 'metrics.json' |
            Sort-Object LastWriteTimeUtc -Descending |
            ForEach-Object {
                $metrics = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
                if ($metrics.requested_train_size -eq $Size) { $metrics }
            } |
            Group-Object query_id |
            ForEach-Object { $_.Group[0] }
    }
}

$lock = [IO.File]::Open((Join-Path $logs '.figura3-dl20.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Write-Output 'Fila iniciada. Conferindo a lista oficial do DL20.'
    $topics = @(& $python -X utf8 $training --listar-topicos)
    if ($LASTEXITCODE -ne 0 -or $topics.Count -ne 28 -or ($topics -notmatch '^\d+$')) {
        throw 'Falha ao carregar os 28 IDs do DL20.'
    }

    $lastCount = -1
    $lastProgress = Get-Date
    while ($true) {
        $completed128 = @(Get-CompletedRuns 128 | Where-Object { $topics -contains $_.query_id })
        if ($completed128.Count -ne $lastCount) {
            Write-Output "Aguardando o lote atual de 128: $($completed128.Count)/28 concluidos."
            $lastCount = $completed128.Count
            $lastProgress = Get-Date
        }
        if ($lastCount -eq 28) { break }
        if (((Get-Date) - $lastProgress).TotalMinutes -ge 45) {
            throw 'O lote de 128 ficou 45 minutos sem novos resultados. Confira o terminal original.'
        }
        Start-Sleep -Seconds 30
    }

    foreach ($size in 128, 64, 192, 256) {
        $completed = @(Get-CompletedRuns $size | Where-Object { $topics -contains $_.query_id })
        foreach ($id in $topics) {
            if ($completed.query_id -contains $id) { continue }
            Write-Output "$(Get-Date -Format s) Treinando topico $id com tamanho solicitado $size."
            & $launcher -Topico $id -Tamanho $size
            if ($LASTEXITCODE -ne 0) {
                throw "Falha ao treinar topico $id com tamanho solicitado $size."
            }
        }
        $completed = @(Get-CompletedRuns $size | Where-Object { $topics -contains $_.query_id })
        if ($completed.Count -ne 28) { throw "Saidas incompletas para tamanho $size." }
        $completed | Sort-Object query_id |
            Export-Csv -LiteralPath (Join-Path $figures "figura3-dl20-$size.csv") -NoTypeInformation -Encoding UTF8
        Write-Output "Tamanho $size concluido: 28/28 topicos."
    }
    Write-Output 'Etapa DL20 da Figura 3 concluida.'
}
finally {
    $lock.Dispose()
}
