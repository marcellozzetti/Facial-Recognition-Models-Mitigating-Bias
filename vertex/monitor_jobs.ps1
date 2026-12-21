# Monitor Vertex AI (Config D) + Local (Config B) experiments
# Usage:
#   .\vertex\monitor_jobs.ps1              -> status once
#   .\vertex\monitor_jobs.ps1 -Watch       -> loop (Ctrl+C para sair)
#   .\vertex\monitor_jobs.ps1 -Watch -Interval 120

param([switch]$Watch, [int]$Interval = 60)

$gcloud = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$proj   = "project-fc013f27-2e9e-4506-891"
$region = "us-central1"
$root   = Split-Path -Parent $PSScriptRoot
$reg    = Get-Content "$PSScriptRoot\jobs_registry.json" | ConvertFrom-Json

# Mapeamento config+seed -> diretorio local de outputs
$metaMap = @{
    "D1_42" = "ablation_D1_siglip_base025"
    "D2_42" = "ablation_D2_siglip_base125"
    "D3_42" = "ablation_D3_siglip_film025"
    "D4_42" = "ablation_D4_siglip_film125"
    "D1_1"  = "ablation_D1_siglip_base025_seed1"
    "D1_2"  = "ablation_D1_siglip_base025_seed2"
    "D2_1"  = "ablation_D2_siglip_base125_seed1"
    "D2_2"  = "ablation_D2_siglip_base125_seed2"
    "D3_1"  = "ablation_D3_siglip_film025_seed1"
    "D3_2"  = "ablation_D3_siglip_film025_seed2"
    "D4_1"  = "ablation_D4_siglip_film125_seed1"
    "D4_2"  = "ablation_D4_siglip_film125_seed2"
}

function Strip-LogPrefix($line) {
    $line -replace "^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ [^\s]+ INFO: ", ""
}

function Get-VertexTrainLine($jobId) {
    $filter = "resource.type=`"ml_job`" resource.labels.job_id=`"$jobId`""
    $lines = & $gcloud logging read $filter `
        --project=$proj --freshness=6h --limit=200 `
        --format="value(textPayload)" 2>$null | `
        Where-Object { $_ -match "TRAIN cfg=|VAL cfg=" }
    if ($lines) { return ($lines | Select-Object -First 1).Trim() }
    return $null
}

function Get-LocalMetaF1($dir) {
    $f = Get-ChildItem $dir -Filter "*_metadata.json" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) {
        try {
            $m = Get-Content $f.FullName | ConvertFrom-Json
            return $m.results.best_val_f1_macro, $m.results.best_epoch
        } catch {}
    }
    return $null, $null
}

function Show-Status {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "=================================================" -ForegroundColor DarkCyan
    Write-Host " Monitor [$ts]" -ForegroundColor DarkCyan
    Write-Host "=================================================" -ForegroundColor DarkCyan

    # ── Vertex AI ─────────────────────────────────────────────────
    Write-Host ""
    Write-Host "[VERTEX AI - Config D]  (12 jobs, quota: 1 T4)" -ForegroundColor Magenta

    # Uma única chamada para listar todos os jobs (mais rápido que 12 describe)
    $allJobs = & $gcloud ai custom-jobs list `
        --project=$proj --region=$region --format=json 2>$null | ConvertFrom-Json

    # Agrupar por config name para display limpo
    $groups = $reg.jobs | Group-Object { $_.name }
    foreach ($grp in ($groups | Sort-Object Name)) {
        $cfgName = $grp.Name
        Write-Host ("  -- {0} --" -f $cfgName) -ForegroundColor DarkGray
        foreach ($j in ($grp.Group | Sort-Object seed)) {
            $vj = $allJobs | Where-Object { $_.name -match $j.id } | Select-Object -First 1
            $state = if ($vj) { $vj.state } else { "UNKNOWN" }

            $elapsed = "--"
            if ($vj -and $vj.startTime) {
                $start = [datetime]$vj.startTime
                $end   = if ($vj.endTime) { [datetime]$vj.endTime } else { Get-Date }
                $span  = $end - $start
                $elapsed = "$([int]$span.TotalHours)h$($span.Minutes.ToString('00'))m"
            }

            switch ($state) {
                "JOB_STATE_SUCCEEDED" {
                    $key = "$($j.name)_$($j.seed)"
                    $metaDir = if ($metaMap[$key]) { "$root\outputs\etapa2\$($metaMap[$key])" } else { $null }
                    $f1, $ep = Get-LocalMetaF1 $metaDir
                    $f1str = if ($f1) { "F1={0:F4} ep={1}" -f $f1, $ep } else { "F1=?" }
                    Write-Host ("     [ OK ] seed={0}  {1}  elapsed={2}" -f $j.seed, $f1str, $elapsed) -ForegroundColor Green
                }
                "JOB_STATE_RUNNING" {
                    $line = Get-VertexTrainLine $j.id
                    $prog = if ($line) { Strip-LogPrefix $line } else { "inicializando..." }
                    Write-Host ("     [ RUN] seed={0}  elapsed={1}" -f $j.seed, $elapsed) -ForegroundColor Cyan
                    Write-Host ("            {0}" -f $prog) -ForegroundColor DarkCyan
                }
                "JOB_STATE_PENDING" {
                    Write-Host ("     [WAIT] seed={0}  na fila" -f $j.seed) -ForegroundColor Yellow
                }
                "JOB_STATE_FAILED" {
                    Write-Host ("     [FAIL] seed={0}  elapsed={1}" -f $j.seed, $elapsed) -ForegroundColor Red
                }
                default {
                    Write-Host ("     [ ?? ] seed={0}  $state" -f $j.seed) -ForegroundColor Gray
                }
            }
        }
    }

    # ── Local ─────────────────────────────────────────────────────
    Write-Host ""

    # GPU stats
    $gpuInfo = nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>$null
    $gpuStr  = if ($gpuInfo) { "GPU: $($gpuInfo.Trim())" } else { "GPU: n/a" }
    Write-Host ("[LOCAL - Config B seed=42]  $gpuStr") -ForegroundColor Magenta

    $localJobs = @(
        @{name="B8"; label="B8 (lam=0.01)"; log="$root\outputs\etapa2\ablation_B8_guidance001\logs\B8_seed42.log"},
        @{name="B9"; label="B9 (lam=0.10)"; log="$root\outputs\etapa2\ablation_B9_guidance01\logs\B9_seed42.log"}
    )

    foreach ($lj in $localJobs) {
        $f = $lj.log
        if (-not (Test-Path $f)) {
            Write-Host ("  [WAIT] {0,-14} log ainda nao criado" -f $lj.label) -ForegroundColor Gray
            continue
        }

        $lines = Get-Content $f -Tail 400 -ErrorAction SilentlyContinue
        if (-not $lines) {
            Write-Host ("  [WAIT] {0,-14} log vazio" -f $lj.label) -ForegroundColor Gray
            continue
        }

        # Checar se completou
        $doneLine = $lines | Where-Object { $_ -match "best_val_f1_macro" } | Select-Object -Last 1
        # Melhor VAL registrado
        $bestF1 = $null; $bestEp = $null
        $valLines = $lines | Where-Object { $_ -match "VAL cfg=" }
        if ($valLines) {
            $lastVal = $valLines | Select-Object -Last 1
            if ($lastVal -match "val_f1=([\d.]+)") { $bestF1 = $matches[1] }
            if ($lastVal -match "ep=(\d+)")         { $bestEp  = $matches[1] }
        }

        # Última linha TRAIN (junta com próxima se Tee-Object quebrou)
        $lastTrain = $null
        for ($i = $lines.Count - 1; $i -ge 0; $i--) {
            if ($lines[$i] -match "TRAIN cfg=") {
                $combined = $lines[$i].Trim()
                if ($i + 1 -lt $lines.Count -and $lines[$i+1] -match "elapsed=") {
                    $combined += " " + $lines[$i+1].Trim()
                }
                $lastTrain = Strip-LogPrefix $combined
                break
            }
        }

        if ($doneLine) {
            $f1m = if ($doneLine -match "best_val_f1_macro=([\d.]+)") { $matches[1] } else { "?" }
            $epB = if ($doneLine -match "best_epoch=(\d+)")            { $matches[1] } else { "?" }
            Write-Host ("  [ OK ] {0,-14} F1={1} best_ep={2}" -f $lj.label, $f1m, $epB) -ForegroundColor Green
        } elseif ($lastTrain) {
            Write-Host ("  [ RUN] {0,-14} {1}" -f $lj.label, $lastTrain) -ForegroundColor Yellow
            if ($bestF1) {
                Write-Host ("         best so far: F1={0} (ep={1})" -f $bestF1, $bestEp) -ForegroundColor DarkYellow
            }
        } else {
            Write-Host ("  [INIT] {0,-14} inicializando..." -f $lj.label) -ForegroundColor DarkYellow
        }
    }

    Write-Host ""
}

if ($Watch) {
    Write-Host "Modo watch (Ctrl+C para sair, intervalo=${Interval}s)" -ForegroundColor DarkGray
    while ($true) {
        Show-Status
        Start-Sleep -Seconds $Interval
    }
} else {
    Show-Status
}
