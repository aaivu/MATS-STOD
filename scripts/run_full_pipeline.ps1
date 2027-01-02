# Full pipeline, both directions: BGE reranker graph + E5b NER (XLM-R, no LLM step) + terminology, then the same
# system without terminology (needed to show what terminology adds).
# Run from the project folder, with the VPN and the ssh tunnel on port 11434 open:
#   Test, 2 letters:  powershell -ExecutionPolicy Bypass -File scripts\run_full_pipeline.ps1 -Test
#   Full run:         powershell -ExecutionPolicy Bypass -File scripts\run_full_pipeline.ps1
#   Only the system with terminology: add -TermsOnly
#   v8 prompt (priya's guidelines and examples) instead of v7: add -V8 (run IDs end in _v8)
# Safe to start again after a stop: finished letters are kept (--skip-done), and evaluations
# whose report already exists are skipped.
#   One direction only: add -Dirs si-ta (or -Dirs ta-si)
#   Translate only, no Excel or entity eval yet: add -NoReports (used by wait_and_run.ps1)
param([switch]$Test, [switch]$TermsOnly, [switch]$V8, [string[]]$Dirs = @("si-ta", "ta-si"),
      [switch]$NoReports, [string]$Suffix = "390docs")
# Accept "-Dirs si-ta,ta-si" also when started with powershell -File (which passes one string).
$Dirs = @($Dirs | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
$py = ".venv\Scripts\python.exe"
$runs = "experiments\full_pipeline"
$reports = "experiments\reports\entity_eval"
$log = "experiments\reports\run_full_pipeline_$(Get-Date -Format yyyyMMdd_HHmm).log"
New-Item -ItemType Directory -Force $reports | Out-Null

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

Write-Step "Checking the reranker, glossary and model server"
& $py -c "import importlib.util as u, sys; sys.exit(u.find_spec('FlagEmbedding') is None)"
if ($LASTEXITCODE -ne 0) {
    Write-Step "STOPPED: the reranker is not installed. Run: uv pip install flagembedding"
    exit 1
}
if (-not (Test-Path "data\glossaries\government.si-ta.json")) {
    Write-Step "STOPPED: glossary missing. Run: $py scripts\make_gov_glossary.py"
    exit 1
}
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

if ($V8 -and -not (Test-Path "configs\experiments\prompt_v8_si-ta.yaml")) {
    Write-Step "STOPPED: configs\experiments\prompt_v8_si-ta.yaml is missing."
    exit 1
}
$tag = if ($V8) { "_v8" } else { "" }
$systems = @("bge_e5b_terms$tag")
if (-not $TermsOnly) { $systems += "bge_e5b$tag" }
$suffix = $Suffix   # full-run IDs end in this, e.g. -Suffix 390docs_v2 for a fresh run
$limit = @()
$passes = 1, 2   # The second pass retries only letters that failed in the first.
if ($Test) { $suffix = "TEST_$(Get-Date -Format MMdd_HHmm)"; $limit = @("--max-docs", "2"); $passes = @(1) }

foreach ($system in $systems) {
    foreach ($dir in $Dirs) {
        $src, $tgt = $dir.Split("-")
        $runId = "${system}_${dir}_$suffix"
        $configs = @("--experiment", "configs/experiments/ner_xlmr_parts_$dir.yaml",
                     "--experiment", "configs/experiments/bge_relation.yaml")
        if ($system -like "bge_e5b_terms*") {
            $configs += @("--experiment", "configs/experiments/terms_$dir.yaml")
        }
        if ($V8) { $configs += @("--experiment", "configs/experiments/prompt_v8_$dir.yaml") }
        $configs += @("--experiment", "configs/experiments/no_cache.yaml")
        foreach ($pass in $passes) {
            Write-Step "Translate $system $dir (pass $pass) -> $runs\$runId"
            Invoke-Logged -m mats_stod.cli translate @configs --source $src --target $tgt `
                --run-id $runId --skip-evaluation --skip-done @limit
        }
    }
}

if ($Test) { Write-Step "TEST DONE. Log: $log"; exit 0 }
if ($NoReports) { Write-Step "TRANSLATION PASS DONE (reports skipped). Log: $log"; exit 0 }

foreach ($dir in $Dirs) {
    foreach ($system in $systems) {
        Write-Step "Excel export $system $dir"
        Invoke-Logged scripts\export_run_excel.py --run "$runs\${system}_${dir}_$suffix"
    }
    $out = "$reports\entity_eval_${dir}_full_pipeline$tag.xlsx"
    if ($TermsOnly) { $out = "$reports\entity_eval_${dir}_full_pipeline${tag}_terms_only.xlsx" }
    if ($suffix -ne "390docs") { $out = $out -replace "\.xlsx$", "_$suffix.xlsx" }
    if (Test-Path $out) { Write-Step "Entity eval ${dir}: $out exists, skipped"; continue }
    $label = if ($V8) { " (v8 prompt)" } else { "" }
    $evalRuns = @("--run", "$runs\bge_e5b_terms${tag}_${dir}_$suffix", "--name", "BGE + E5b + terminology$label")
    if (-not $TermsOnly) {
        $evalRuns += @("--run", "$runs\bge_e5b${tag}_${dir}_$suffix", "--name", "BGE + E5b$label")
    }
    Write-Step "Entity eval ${dir} -> $out"
    Invoke-Logged scripts\evaluate_net.py --direction $dir `
        --add-to "$reports\entity_eval_${dir}_7systems.xlsx" @evalRuns --out $out
}

Write-Step "ALL DONE. Log: $log"
