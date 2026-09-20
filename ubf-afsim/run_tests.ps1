$ErrorActionPreference = "Stop"

$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = Split-Path -Parent $project
$afsim = Join-Path $workspace "afsim-2.9.0-win64"
$mission = Join-Path $afsim "bin\mission.exe"
$pluginDir = Join-Path $project "build\plugin"

function Require-Text([string]$name, [string]$text, [string[]]$markers) {
   foreach ($marker in $markers) {
      if (-not $text.Contains($marker)) {
         throw "$name did not produce required evidence: $marker"
      }
   }
}

function Invoke-Mission([string]$name, [string]$directory, [string]$file, [string[]]$markers) {
   Push-Location $directory
   try {
      $lines = & $mission $file 2>&1 | ForEach-Object { "$_" }
      if ($LASTEXITCODE -ne 0) { throw "$name exited with code $LASTEXITCODE" }
      $text = $lines -join "`n"
      Require-Text $name $text $markers
      $lines | Where-Object { $_ -like "-PASS-*" }
   }
   finally { Pop-Location }
}

if (-not (Test-Path -LiteralPath $mission)) { throw "AFSIM Mission was not found: $mission" }

Write-Host "[1/8] build and test UBF core"
$coreBuild = & cmd /c (Join-Path $project "build_core.cmd") 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw ($coreBuild -join "`n") }
$coreOutput = & (Join-Path $project "build\core\ubf_core_self_test.exe") (Join-Path $project "config\ubf_model.xml") 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw ($coreOutput -join "`n") }
Require-Text "UBF core" ($coreOutput -join "`n") @(
   "PAPER_UBF_DEMO|",
   "-PASS- UBF core"
)
$coreOutput | Where-Object { $_ -like "-PASS-*" }

Write-Host "[2/8] build AFSIM plugin"
$pluginBuild = & cmd /c (Join-Path $project "build_plugin.cmd") 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw ($pluginBuild -join "`n") }
$p6dofPlugin = Join-Path $afsim "bin\wsf_plugins\wsf_p6dof.dll"
Copy-Item -LiteralPath $p6dofPlugin -Destination $pluginDir -Force

$env:WSF_PLUGIN_PATH = $pluginDir
$env:PATH = (Join-Path $afsim "bin") + ";" + $env:PATH

Write-Host "[3/8] standard mover closed loop"
Invoke-Mission "standard mover" (Join-Path $project "scenarios\standard_mover") "ubf_standard_mover.txt" @(
   "-PASS- UBF standard-mover integration",
   "COLLISION_WARNING",
   "exclusive-conflict",
   "sensor-on",
   "status-message-sent"
)
Write-Host "[4/8] natural-conflict mission effect"
Invoke-Mission "mission effect" (Join-Path $project "scenarios") "ubf_effectiveness.txt" @(
   "-PASS- UBF mission effect",
   "UBF_THREAT|",
   "events=COLLISION_WARNING",
   "events=COLLISION_CLEAR",
   "exclusive-conflict",
   "sensor-on",
   "status-message-sent",
   "mover-accepted-avoidance",
   "mover-accepted-waypoint",
   "EFFECT|"
)
Write-Host "[5/8] multi-UAV assignment and perception"
Invoke-Mission "multi-capability" (Join-Path $project "scenarios") "ubf_multi_capability.txt" @(
   "-PASS- UBF multi-capability",
   "UBF_ASSIGN|time=1|agent=uav-alpha|target=target-alpha",
   "UBF_ASSIGN|time=1|agent=uav-bravo|target=target-bravo",
   "UBF_ASSIGN|time=1|agent=uav-charlie|target=target-charlie",
   "task-assigned:target-alpha",
   "target-detected:target-alpha",
   "target-identified:target-alpha:TASK_TARGET_ALPHA",
   "target-tracked:target-alpha",
   "target-identified:target-bravo:TASK_TARGET_BRAVO",
   "target-identified:target-charlie:TASK_TARGET_CHARLIE",
   "SENSING:exclusive-conflict",
   "MULTI_EFFECT|"
)
Write-Host "[6/8] P6DOF route control"
Invoke-Mission "P6DOF route" (Join-Path $project "scenarios\p6dof") "ubf_p6dof_route_test.txt" @(
   "-PASS- UBF P6DOF route control",
   "mover-accepted-waypoint"
)
Write-Host "[7/8] P6DOF avoidance and recovery"
Invoke-Mission "P6DOF closed loop" (Join-Path $project "scenarios\p6dof") "ubf_p6dof_closed_loop.txt" @(
   "-PASS- UBF P6DOF closed loop",
   "COLLISION_WARNING",
   "COLLISION_CLEAR",
   "exclusive-conflict",
   "sensor-on",
   "status-message-sent",
   "mover-accepted-avoidance",
   "mover-accepted-waypoint"
)
Write-Host "[8/8] P6DOF level-flight regression"
Invoke-Mission "P6DOF level-flight regression" (Join-Path $workspace "afsim-uav-model") "p6dof_smoke_test.txt" @(
   "-PASS- Generic UAV P6DOF level flight"
)

Write-Host "-PASS- all UBF-AFSIM checks"
