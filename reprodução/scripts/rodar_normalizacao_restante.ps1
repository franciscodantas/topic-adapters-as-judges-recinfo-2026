$ErrorActionPreference = 'Stop'
$folder = Split-Path -Parent $PSScriptRoot
$predictions = Join-Path $folder 'predicoes/treinos'
$logs = Join-Path $folder 'logs'
$figures = Join-Path $folder 'resultados/figura3'
$launcher = Join-Path $PSScriptRoot 'treinar_dl20_cuda.ps1'
$collections = @{ dl19 = 29; dl20 = 28 }

function Get-Runs([string]$Collection, [int]$Size, [switch]$Corrected) {
    $name = "outputs_${Collection}_$Size"
    if ($Corrected) { $name += '_normalizacao_lote' }
    $directory = Join-Path $predictions $name
    if (Test-Path -LiteralPath $directory) {
        Get-ChildItem -LiteralPath $directory -Recurse -File -Filter 'metrics.json' |
            Sort-Object LastWriteTimeUtc -Descending |
            ForEach-Object {
                $m = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
                if ($m.requested_train_size -eq $Size -and
                    (-not $Corrected -or ($m.reference_split_verified -and
                    $m.loss_normalization -eq 'effective_batch_weight_sum'))) { $m }
            } |
            Group-Object query_id |
            ForEach-Object { $_.Group[0] }
    }
}

$ownLock = [IO.File]::Open((Join-Path $logs '.normalizacao-restante.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Write-Output 'Aguardando todos os resultados corrigidos de 64.'
    while ($true) {
        $ready = @($collections.Keys | Where-Object {
            @(Get-Runs $_ 64 -Corrected).Count -eq $collections[$_]
        })
        if ($ready.Count -eq $collections.Count) { break }
        Start-Sleep -Seconds 30
    }

    $comparison = foreach ($collection in 'dl19', 'dl20') {
        $before = @(Get-Runs $collection 64)
        $after = @(Get-Runs $collection 64 -Corrected)
        if ($before.Count -ne $after.Count -or
            (Compare-Object ($before.query_id | Sort-Object) ($after.query_id | Sort-Object))) {
            throw "Topicos incompativeis na comparacao de $collection."
        }
        $row = [ordered]@{ collection = $collection; topics = $after.Count }
        foreach ($metric in 'recall', 'precision', 'f1') {
            $row["${metric}_before"] = ($before | Measure-Object -Property $metric -Average).Average
            $row["${metric}_after"] = ($after | Measure-Object -Property $metric -Average).Average
        }
        [pscustomobject]$row
    }
    $improved = @($comparison | Where-Object { $_.f1_after -gt $_.f1_before }).Count -eq $collections.Count
    $summary = [pscustomobject]@{ start_remaining = $improved; comparison = $comparison }
    $result = Join-Path $folder 'resultados/normalizacao-64-comparacao.json'
    $summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$result.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$result.tmp" -Destination $result -Force
    $summary | ConvertTo-Json -Depth 4 | Write-Output
    if (-not $improved) {
        Write-Output 'O F1 medio nao melhorou nas duas colecoes. Nenhum treino novo iniciado.'
        return
    }

    $dl20Lock = $null
    $dl19Lock = $null
    try {
        while ($null -eq $dl20Lock -or $null -eq $dl19Lock) {
            try {
                $dl20Lock = [IO.File]::Open((Join-Path $logs '.figura3-dl20.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
                $dl19Lock = [IO.File]::Open((Join-Path $logs '.figura3-dl19.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
            }
            catch [IO.IOException] {
                if ($null -ne $dl20Lock) { $dl20Lock.Dispose(); $dl20Lock = $null }
                Start-Sleep -Seconds 15
            }
        }
        $env:HF_HUB_OFFLINE = '1'
        Write-Output 'F1 medio melhorou nas duas colecoes. Iniciando os tamanhos 128, 192 e 256 na GPU.'
        foreach ($collection in 'dl19', 'dl20') {
            foreach ($size in 128, 192, 256) {
                $reference = @(Get-Runs $collection $size | Sort-Object query_id)
                if ($reference.Count -ne $collections[$collection]) { throw "Referencia incompleta: $collection / $size." }
                $done = @(Get-Runs $collection $size -Corrected)
                foreach ($run in $reference) {
                    $topic = $run.query_id
                    if ($done.query_id -contains $topic) { continue }
                    Write-Output "$(Get-Date -Format s) $collection/$topic, tamanho $size."
                    & $launcher -Colecao $collection -Topico $topic -Tamanho $size -NormalizarLoteEfetivo
                    if ($LASTEXITCODE -ne 0) { throw "Falha no treino de $collection/$topic, tamanho $size." }
                }
                $done = @(Get-Runs $collection $size -Corrected | Sort-Object query_id)
                if ($done.Count -ne $collections[$collection]) { throw "Resultados incompletos: $collection / $size." }
                $done | Export-Csv -LiteralPath (Join-Path $figures "figura3-$collection-$size-corrigido.csv") -NoTypeInformation -Encoding UTF8
            }
        }
        Write-Output 'Retreino da Figura 3 para DL19 e DL20 concluido.'
    }
    finally {
        if ($null -ne $dl19Lock) { $dl19Lock.Dispose() }
        if ($null -ne $dl20Lock) { $dl20Lock.Dispose() }
    }
}
finally {
    $ownLock.Dispose()
}
