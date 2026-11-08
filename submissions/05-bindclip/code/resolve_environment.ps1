$ErrorActionPreference = 'Stop'
$submission = Split-Path -Parent $PSScriptRoot
$env:MAMBA_ROOT_PREFIX = Join-Path $submission '.cache/mamba'
$env:APPDATA = Join-Path $submission '.cache/appdata'
$env:CONDA_OVERRIDE_CUDA = '11.8'
$env:CONDA_OVERRIDE_GLIBC = '2.17'
$output = & (Join-Path $submission '.cache/micromamba.exe') create --dry-run --json --platform linux-64 --override-channels --no-rc -p (Join-Path $submission '.cache/linux-env') -f (Join-Path $submission 'runpack/environment.input.yml')
$exitCode = $LASTEXITCODE
$output | Set-Content -Encoding UTF8 (Join-Path $submission '.cache/linux-solve.json')
exit $exitCode
