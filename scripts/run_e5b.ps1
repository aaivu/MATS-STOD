# E5b = E5 without the LLM NER step (XLM-R + tables + component lookup), both directions,
# then the Excel exports and entity evaluations. Translations run first, one after the other,
# so the CPU-heavy evaluations never overlap a timed run.
# Run from the project folder, with the VPN and the ssh tunnel on port 11434 open:
#   powershell -ExecutionPolicy Bypass -File scripts\run_e5b.ps1
# Safe to start again after a stop: finished letters are kept (--skip-done).

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
$py = ".venv\Scripts\python.exe"
$reports = "experiments\reports\entity_eval"
$log = "experiments\reports\run_e5b_$(Get-Date -Format yyyyMMdd_HHmm).log"

function Write-Step($text) {
    $line = "`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $text"
    Write-Host $line -ForegroundColor Cyan
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Logged {
    # Runs python with the given arguments; output goes to the screen and the log file.
    & $py @args 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
}

Write-Step "Checking the model server"
try {
    $models = Invoke-RestMethod -Uri "$($env:OPENAI_BASE_URL)/models" -TimeoutSec 15
    if (-not ($models.data.id -contains "gemma4:12b")) { throw "gemma4:12b not listed" }
} catch {
    Write-Step "STOPPED: model server not reachable ($_). Open the VPN and ssh tunnel, then run again."
    exit 1
}

foreach ($dir in @("si-ta", "ta-si")) {
    $src, $tgt = $dir.Split("-")
    $runId = "ner_xlmr_parts_${dir}_390docs"
    # Second pass retries only letters that failed in the first (e.g. a dropped connection).
    foreach ($pass in 1, 2) {
        Write-Step "Translate $dir (pass $pass) -> experiments\ner_table\$runId"
        Invoke-Logged -m mats_stod.cli translate `
            --experiment "configs/experiments/ner_xlmr_parts_$dir.yaml" `
            --experiment configs/experiments/no_cache.yaml `
            --source $src --target $tgt --run-id $runId --skip-evaluation --skip-done
    }
}

foreach ($dir in @("si-ta", "ta-si")) {
    Write-Step "Excel export $dir"
    Invoke-Logged scripts\export_run_excel.py --run "experiments\ner_table\ner_xlmr_parts_${dir}_390docs"
}

# Ta->Si has no 5-system sheet yet: add E5 first.
if (-not (Test-Path "$reports\entity_eval_ta-si_5systems.xlsx")) {
    Write-Step "Entity eval ta-si: add E5 -> entity_eval_ta-si_5systems.xlsx"
    Invoke-Logged scripts\evaluate_net.py --direction ta-si `
        --add-to "$reports\entity_eval_ta-si_4systems.xlsx" `
        --run experiments\ner_table\ner_hybrid_add_parts_ta-si_390docs `
        --name "E5: E4 + component lookup" --out "$reports\entity_eval_ta-si_5systems.xlsx"
}

foreach ($dir in @("si-ta", "ta-si")) {
    Write-Step "Entity eval ${dir}: add E5b -> entity_eval_${dir}_6systems.xlsx"
    Invoke-Logged scripts\evaluate_net.py --direction $dir `
        --add-to "$reports\entity_eval_${dir}_5systems.xlsx" `
        --run "experiments\ner_table\ner_xlmr_parts_${dir}_390docs" `
        --name "E5b: E5 without LLM NER" --out "$reports\entity_eval_${dir}_6systems.xlsx"
}

Write-Step "ALL DONE. Log: $log"
