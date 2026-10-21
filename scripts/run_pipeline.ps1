# Daily run (CSV in, review workbook out)
#   1. export sql\lr_transporter_merged_console.sql from the BigQuery console as CSV
#   2. drop the CSV into <data root>\raw\incoming\   (data\raw\incoming by default,
#      or the Google Drive folder when LR_DATA_ROOT is set, see README)
#   3. powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1
# The newest CSV in raw\incoming is verified as a stratified sample (default 150 rows,
# hard cap 500) and then moved to raw\processed. Use -Sample 0 for a 500-row batch,
# -All to verify EVERY row of the CSV (no sample, no 500 cap),
# -Input <file> to pick a specific CSV, -DataRoot <folder> to use another data folder.
param(
  [string]$Input = "",
  [int]$Sample = -1,
  [switch]$All,
  [string]$DataRoot = "",
  [ValidateSet("easyocr","cascade")] [string]$Engine = "easyocr"
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
if ($DataRoot -ne "") { $env:LR_DATA_ROOT = $DataRoot }
$py = ".\.venv\Scripts\python.exe"
$sampleArgs = @("--daily-sample")
if ($Sample -gt 0) { $sampleArgs = @("--sample", $Sample) }
if ($Sample -eq 0) { $sampleArgs = @() }
if ($All) { $sampleArgs = @("--all") }
$inputArgs = @()
if ($Input -ne "") { $inputArgs = @("--input", $Input) }
# --archive: the CSV is moved from raw\incoming to raw\processed after a successful run
& $py -m lr_verify.cli run @inputArgs --engine $Engine --archive @sampleArgs
exit $LASTEXITCODE
