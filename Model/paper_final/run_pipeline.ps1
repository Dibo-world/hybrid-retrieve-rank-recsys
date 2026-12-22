param(
    [string]$RunId = "final",
    [string]$Device = "auto",
    [string]$GraphVariant = "graph_ui_item_category",
    [switch]$WithSensitivity,
    [switch]$SkipPlot,
    [int]$PrimaryK = 50,
    [int]$SensitivityK = 50
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$MainPy = Join-Path $PSScriptRoot "main.py"

$ArgsList = @(
    $MainPy,
    "run-all",
    "--run-id", $RunId,
    "--graph-variant", $GraphVariant,
    "--device", $Device,
    "--primary-k", "$PrimaryK",
    "--sensitivity-k", "$SensitivityK"
)

if ($WithSensitivity) {
    $ArgsList += "--with-sensitivity"
}
if ($SkipPlot) {
    $ArgsList += "--skip-plot"
}

& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
