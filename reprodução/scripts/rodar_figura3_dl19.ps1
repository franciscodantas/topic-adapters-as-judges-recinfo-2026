$ErrorActionPreference = 'Stop'

$folder = Split-Path -Parent $PSScriptRoot
$predictions = Join-Path $folder 'predicoes/treinos'
$logs = Join-Path $folder 'logs'
$figures = Join-Path $folder 'resultados/figura3'
$python = Join-Path (Split-Path -Parent $folder) '.venv/Scripts/python.exe'
$training = Join-Path $PSScriptRoot 'treinar_dl20.py'
$launcher = Join-Path $PSScriptRoot 'treinar_dl20_cuda.ps1'
$sizes = 64, 128, 192, 256

function Get-CompletedRuns([int]$Size) {
    $directory = Join-Path $predictions "outputs_dl19_$Size"
    if (Test-Path -LiteralPath $directory) {
        Get-ChildItem -LiteralPath $directory -Recurse -File -Filter 'metrics.json' |
            Sort-Object LastWriteTimeUtc -Descending |
            ForEach-Object {
                $metrics = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
                if ($metrics.collection -eq 'dl19' -and $metrics.requested_train_size -eq $Size) {
                    $metrics
                }
            } |
            Group-Object query_id |
            ForEach-Object { $_.Group[0] }
    }
}

$lock = [IO.File]::Open((Join-Path $logs '.figura3-dl19.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Write-Output 'Fila do DL19 iniciada. Conferindo os topicos da Figura 3.'
    $topics = @(& $python -X utf8 $training --colecao dl19 --listar-topicos)
    if ($LASTEXITCODE -ne 0 -or $topics.Count -ne 29 -or ($topics -notmatch '^\d+$')) {
        throw 'Falha ao carregar os 29 IDs da Figura 3 para o DL19.'
    }

    Write-Output '29 topicos confirmados. Aguardando o DL20 finalizar os quatro tamanhos.'
    $dl20LockPath = Join-Path $logs '.figura3-dl20.lock'
    $dl20Lock = $null
    while ($null -eq $dl20Lock) {
        $finishedSizes = @($sizes | Where-Object {
            $csv = Join-Path $figures "figura3-dl20-$_.csv"
            (Test-Path -LiteralPath $csv) -and (@(Import-Csv -LiteralPath $csv).Count -eq 28)
        })
        if ($finishedSizes.Count -eq $sizes.Count) {
            try {
                $dl20Lock = [IO.File]::Open($dl20LockPath, 'OpenOrCreate', 'ReadWrite', 'None')
            }
            catch [IO.IOException] {
                # The DL20 queue is still exiting after writing its last CSV.
            }
        }
        if ($null -eq $dl20Lock) { Start-Sleep -Seconds 30 }
    }

    try {
        Write-Output 'DL20 concluido. Preparando os dados do DL19.'
        & $python -X utf8 $training --colecao dl19 --preparar-todos
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao preparar os dados do DL19.' }

        foreach ($size in $sizes) {
            $completed = @(Get-CompletedRuns $size | Where-Object { $topics -contains $_.query_id })
            foreach ($id in $topics) {
                if ($completed.query_id -contains $id) { continue }
                Write-Output "$(Get-Date -Format s) DL19: treinando topico $id com tamanho solicitado $size."
                & $launcher -Colecao dl19 -Topico $id -Tamanho $size
                if ($LASTEXITCODE -ne 0) { throw "Falha no topico $id com tamanho solicitado $size." }
            }
            $completed = @(Get-CompletedRuns $size | Where-Object { $topics -contains $_.query_id })
            if ($completed.Count -ne 29) { throw "Saidas incompletas para tamanho $size." }
            $completed | Sort-Object query_id |
                Export-Csv -LiteralPath (Join-Path $figures "figura3-dl19-$size.csv") -NoTypeInformation -Encoding UTF8
            Write-Output "DL19 com tamanho $size concluido: 29/29 topicos."
        }
    }
    finally {
        $dl20Lock.Dispose()
    }
    Write-Output 'Etapa DL19 da Figura 3 concluida.'
}
finally {
    $lock.Dispose()
}
