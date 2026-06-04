$ErrorActionPreference = 'Stop'

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = 'D:\AI_Project_MDT-Gate\.venv-pytorch\Scripts\python.exe'
$CacheRoot = 'D:\AI_Project_MDT-Gate\.cache'

$env:PIP_CACHE_DIR = Join-Path $CacheRoot 'pip'
$env:TEMP = Join-Path $CacheRoot 'tmp'
$env:TMP = Join-Path $CacheRoot 'tmp'
$env:AI_PROJECT_CACHE = $CacheRoot
$env:MPLCONFIGDIR = Join-Path $CacheRoot 'matplotlib'
$env:TORCH_HOME = Join-Path $CacheRoot 'torch'

New-Item -ItemType Directory -Force -Path `
    $env:PIP_CACHE_DIR, `
    $env:TEMP, `
    $env:MPLCONFIGDIR, `
    $env:TORCH_HOME | Out-Null

Set-Location $ProjectDir
& $Python (Join-Path $ProjectDir 'train_cnn_iqa.py') @args
