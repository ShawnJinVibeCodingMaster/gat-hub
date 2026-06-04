$ErrorActionPreference = 'Stop'

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = 'D:\AI_Project_MDT-Gate\.venv-pytorch\Scripts\python.exe'
$CacheRoot = 'D:\AI_Project_MDT-Gate\.cache'

$env:PIP_CACHE_DIR = Join-Path $CacheRoot 'pip'
$env:TEMP = Join-Path $CacheRoot 'tmp'
$env:TMP = Join-Path $CacheRoot 'tmp'
$env:AI_PROJECT_CACHE = $CacheRoot
$env:MPLCONFIGDIR = Join-Path $CacheRoot 'matplotlib'

New-Item -ItemType Directory -Force -Path `
    $env:PIP_CACHE_DIR, `
    $env:TEMP, `
    $env:MPLCONFIGDIR | Out-Null

Set-Location $ProjectDir
& $Python (Join-Path $ProjectDir 'train_feature_iqa.py') @args
