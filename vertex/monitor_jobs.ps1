# Monitor Vertex AI (Config D) + Local (Config B) experiments
# Usage:
#   .\vertex\monitor_jobs.ps1              -> status once
#   .\vertex\monitor_jobs.ps1 -Watch       -> loop (Ctrl+C to stop)
#   .\vertex\monitor_jobs.ps1 -Watch -Interval 120

param([switch]$Watch, [int]$Interval = 60)

$gcloud  = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$gsutil  = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gsutil.cmd"
$proj    = "project-fc013f27-2e9e-4506-891"
$region  = "us-central1"
$root    = Split-Path -Parent $PSScriptRoot
$reg     = Get-Content "$PSScriptRoot\jobs_registry.json" | ConvertFrom-Json

function Get-VertexTrainLine($jobId) {
    # Busca última linha TRAIN ou VAL do Cloud Logging (somente jobs RUNNING)
    $filter = "resource.type=`"ml_job`" resource.labels.job_id=`"$jobId`""
    $lines = & $gcloud logging read $filter `
        --project=$proj --freshness=6h --limit=300 `
        --format="value(textPayload)" 2>$null | `
        Where-Object { $_ -match "TRAIN cfg=|VAL cfg=|wrapper.*Running|wrapper.*Upload" }
    if ($lines) { return ($lines | Select-Object -First 1).Trim() }
    return $null
}

function Get-StateColor($state) {
    switch ($state) {
        "JOB_STATE_PENDING"   { return "Yellow" }
        "JOB_STATE_RUNNING"   { return "Cyan"   }
        "JOB_STATE_SUCCEEDED" { return "Green"  }
        "JOB_STATE_FAILED"    { return "Red"    }
        default               { return "White"  }
    }
}

function Get-StateBadge($state) {
    switch ($state) {
        "JOB_STATE_PENDING"   { return "[WAIT]" }
        "JOB_STATE_RUNNING"   { return "[ RUN]" }
        "JOB_STATE_SUCCEEDED" { return "[ OK ]" }
        "JOB_STATE_FAILED"    { return "[FAIL]" }
        default               { return "[ ?? ]" }
    }
}

function Show-Status {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "=================================================" -ForegroundColor DarkCyan
    Write-Host " Monitor [$ts]" -ForegroundColor DarkCyan
    Write-Host "=================================================" -ForegroundColor DarkCyan

    # ── Vertex AI ────────────────────────────────────────────────
    Write-Host ""
    Write-Host "[VERTEX AI - Config D]" -ForegroundColor Magenta

    foreach ($j in $reg.jobs) {
        try {
            $raw = & $gcloud ai custom-jobs describe `
                "projects/450070679857/locations/$region/customJobs/$($j.id)" `
                --project=$proj --region=$region --format=json 2>$null | ConvertFrom-Json

            $state = $raw.state
            if (-not $state) { $state = "UNKNOWN" }

            $elapsed = "--:--:--"
            if ($raw.startTime) {
                $start = [datetime]$raw.startTime
                if ($raw.endTime) { $end = [datetime]$raw.endTime } else { $end = Get-Date }
                $span = $end - $start
                $elapsed = "$([int]$span.TotalHours)h$($span.Minutes.ToString('00'))m"
            }

            $badge = Get-StateBadge $state
            $color = Get-StateColor $state
            Write-Host ("  {0} {1,-42} elapsed={2}" -f $badge, $j.display, $elapsed) -ForegroundColor $color

            if ($state -eq "JOB_STATE_RUNNING") {
                $trainLine = Get-VertexTrainLine $j.id
                if ($trainLine) {
                    # Extrai só a parte útil (remove timestamp e nome do logger)
                    $short = $trainLine -replace "^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ [^\s]+ INFO: ", ""
                    Write-Host ("         {0}" -f $short) -ForegroundColor DarkCyan
                } else {
                    Write-Host ("         inicializando / baixando dados...") -ForegroundColor DarkGray
                }
            }

        } catch {
            Write-Host ("  [ERR] {0}" -f $j.display) -ForegroundColor Red
        }
    }

    # ── Local ────────────────────────────────────────────────────
    Write-Host ""
    Write-Host "[LOCAL - Config B seed=42]" -ForegroundColor Magenta

    $localJobs = @(
        @{name="B8_guid001"; log="$root\outputs\etapa2\ablation_B8_guidance001\logs\B8_seed42.log"},
        @{name="B9_guid01";  log="$root\outputs\etapa2\ablation_B9_guidance01\logs\B9_seed42.log"}
    )

    foreach ($lj in $localJobs) {
        $f = $lj.log
        if (Test-Path $f) {
            $lines = Get-Content $f -Tail 300 -ErrorAction SilentlyContinue
            # ultima linha VAL (tem F1 macro)
            $lastVal   = ($lines | Where-Object { $_ -match "VAL cfg=|val_f1|F1_macro" }) | Select-Object -Last 1
            # ultima linha TRAIN — junta com linha seguinte se contiver elapsed= (Tee-Object quebra linha longa)
            $lastTrain = $null
            for ($i = $lines.Count - 1; $i -ge 0; $i--) {
                if ($lines[$i] -match "TRAIN cfg=") {
                    $combined = $lines[$i].Trim()
                    if ($i + 1 -lt $lines.Count -and $lines[$i+1] -match "elapsed=") {
                        $combined += " " + $lines[$i+1].Trim()
                    }
                    $lastTrain = $combined
                    break
                }
            }

            # strip timestamp + logger prefix para exibição limpa
            $fmt = { param($l) $l -replace "^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ [^\s]+ INFO: ", "" }

            if ($lastVal) {
                Write-Host ("  [ RUN] {0,-14} {1}" -f $lj.name, (& $fmt $lastVal.Trim())) -ForegroundColor Cyan
            } elseif ($lastTrain) {
                Write-Host ("  [ RUN] {0,-14} {1}" -f $lj.name, (& $fmt $lastTrain.Trim())) -ForegroundColor Yellow
            } elseif ($lines) {
                Write-Host ("  [INIT] {0,-14} inicializando..." -f $lj.name) -ForegroundColor DarkYellow
            } else {
                Write-Host ("  [WAIT] {0,-14} log vazio" -f $lj.name) -ForegroundColor Gray
            }
        } else {
            Write-Host ("  [WAIT] {0,-14} log ainda nao criado" -f $lj.name) -ForegroundColor Gray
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
