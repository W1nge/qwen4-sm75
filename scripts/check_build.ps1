param(
    [switch]$KeepLog,
    [string]$Arch = "sm_75",
    [string]$Out = "qwen4-sm75.exe"
)
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "build_fast.ps1"
& $script -Clean -Arch $Arch -Out $Out
exit $LASTEXITCODE
