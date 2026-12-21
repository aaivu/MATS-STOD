# E6 = E5 + morphology-aware (stem) entity lookup, both directions, then the Excel exports and
# entity evaluations. Translations run first, one after the other, so the CPU-heavy evaluations
# never overlap a timed run.
# Run from the project folder, with the VPN and the ssh tunnel on port 11434 open:
#   powershell -ExecutionPolicy Bypass -File scripts\run_e6.ps1
# Safe to start again after a stop: finished letters are kept (--skip-done), letters that failed
# part-way are started again, and evaluations whose report already exists are skipped.

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
$py = ".venv\Scripts\python.exe"
$reports = "experiments\reports\entity_eval"
$log = "experiments\reports\run_e6_$(Get-Date -Format yyyyMMdd_HHmm).log"

function Write-Step($text) {
    $line = "`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $text"
    Write-Host $line -ForegroundColor Cyan
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Logged {
    # Runs python with the given arguments; output goes to the screen and the log (UTF-8).
    & $py @args 2>&1 | ForEach-Object {
        $text = "$_"
        Write-Host $text
        Add-Content -Path $log -Value $text -Encoding utf8
    }
}

Write-Step "Checking the model server"
try {
    $models = Invoke-RestMethod -Uri "$($env:OPENAI_BASE_URL)/models" -TimeoutSec 15
    if (-not ($models.data.id -contains "gemma4:12b")) { throw "gemma4:12b not listed" }
} catch {
    Write-Step "STOPPED: model server not reachable ($_). Open the VPN and ssh tunnel, then run again."
    exit 1
}
# Timings are only clean when no one else's model shares the GPU.
try {
    $loaded = (Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps" -TimeoutSec 15).models.name |
        Where-Object { $_ -and $_ -ne "gemma4:12b" }
    if ($loaded) { Write-Step "WARNING: other model(s) on the GPU now: $($loaded -join ', '). Timings may be slow." }
} catch {}

foreach ($dir in @("si-ta", "ta-si")) {
    $src, $tgt = $dir.Split("-")
    $runId = "ner_hybrid_add_parts_stem_${dir}_390docs"
    # Second pass retries only letters that failed in the first (e.g. a dropped connection).
    foreach ($pass in 1, 2) {
        Write-Step "Translate $dir (pass $pass) -> experiments\ner_table\$runId"
        Invoke-Logged -m mats_stod.cli translate `
            --experiment "configs/experiments/ner_hybrid_add_parts_stem_$dir.yaml" `
            --experiment configs/experiments/no_cache.yaml `
            --source $src --target $tgt --run-id $runId --skip-evaluation --skip-done
    }
}

foreach ($dir in @("si-ta", "ta-si")) {
    Write-Step "Excel export $dir"
    Invoke-Logged scripts\export_run_excel.py --run "experiments\ner_table\ner_hybrid_add_parts_stem_${dir}_390docs"
}

foreach ($dir in @("si-ta", "ta-si")) {
    $out = "$reports\entity_eval_${dir}_7systems.xlsx"
    if (Test-Path $out) { Write-Step "Entity eval ${dir}: $out exists, skipped"; continue }
    Write-Step "Entity eval ${dir}: add E6 -> $out"
    Invoke-Logged scripts\evaluate_net.py --direction $dir `
        --add-to "$reports\entity_eval_${dir}_6systems.xlsx" `
        --run "experiments\ner_table\ner_hybrid_add_parts_stem_${dir}_390docs" `
        --name "E6: E5 + stem lookup" --out $out
}

Write-Step "ALL DONE. Log: $log"
