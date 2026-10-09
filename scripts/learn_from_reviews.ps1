# Feed reviewed workbooks back into the model.
#   1. the ops team fills the "Human Verdict" dropdown (and "Correct Transporter Name" when known)
#      in the workbook from output\ and saves it into feedback\ (data\feedback by default,
#      or the Google Drive folder when LR_DATA_ROOT is set)
#   2. run:  powershell -ExecutionPolicy Bypass -File scripts\learn_from_reviews.ps1
# Every workbook in feedback\ that is not yet listed in feedback\learned_workbooks.txt is
# ingested (max 500 rows each).
param([string]$DataRoot = "")
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
if ($DataRoot -ne "") { $env:LR_DATA_ROOT = $DataRoot }
$py = ".\.venv\Scripts\python.exe"
& $py -m lr_verify.cli learn
exit $LASTEXITCODE
