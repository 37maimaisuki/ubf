param([switch]$FaultCheck)
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$mission = Join-Path $taskRoot '../../afsim-2.9.0-win64/bin/mission.exe'
$python = 'C:/Users/晚上上线/AppData/Local/Programs/Python/Python313/python.exe'
$runRoot = if ($FaultCheck) { Join-Path $taskRoot 'fault_check' } else { $taskRoot }
$oldPluginPath = $env:WSF_PLUGIN_PATH
try {
    $env:WSF_PLUGIN_PATH = Join-Path $taskRoot 'plugin'
    Push-Location $runRoot
    & $mission scenario.txt *> run.log
    if ($LASTEXITCODE -ne 0) { throw 'AFSIM run failed. See run.log.' }
    if (Select-String -LiteralPath run.log -Pattern 'FATAL|Unknown identifier|Unable to compile' -Quiet) { throw 'AFSIM input failed.' }
    & $python -X utf8 (Join-Path $taskRoot 'verify.py') $runRoot *> verification.log
    if ($LASTEXITCODE -ne 0) { throw 'Scene validation failed. See verification.log.' }
    & $python -X utf8 (Join-Path $taskRoot 'verify_ubf.py') $runRoot *> ubf_verification.log
    if ($LASTEXITCODE -ne 0) { throw 'UBF validation failed. See ubf_verification.log.' }
    Write-Output "Verified AFSIM + UBF run: $runRoot"
} finally {
    Pop-Location
    $env:WSF_PLUGIN_PATH = $oldPluginPath
}
