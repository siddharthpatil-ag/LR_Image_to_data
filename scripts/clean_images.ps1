# Free disk space: delete downloaded LR photos that already have a cached OCR result.
#   powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1            # cached photos only
#   powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1 -All       # every photo
#   powershell -ExecutionPolicy Bypass -File scripts\clean_images.ps1 -OutputsOlderThan 30
param([switch]$All, [int]$OutputsOlderThan = -1, [switch]$DryRun, [string]$DataRoot = "")
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
if ($DataRoot -ne "") { $env:LR_DATA_ROOT = $DataRoot }
$py = ".\.venv\Scripts\python.exe"
$a = @()
if ($All) { $a += "--all" }
if ($DryRun) { $a += "--dry-run" }
if ($OutputsOlderThan -ge 0) { $a += @("--outputs-older-than", $OutputsOlderThan) }
& $py -m lr_verify.cli clean @a
exit $LASTEXITCODE
