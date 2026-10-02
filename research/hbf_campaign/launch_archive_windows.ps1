param(
    [string]$Distribution = 'Ubuntu-22.04',
    [string]$Client = '/home/kyb/HBFidea/manager/autonomous_client/releases/dcfdf3604c0e9f00f10efb5e4976e80d4f7ebc10/local_archive.py',
    [string]$Config = '/home/kyb/HBFidea/manager/autonomous_client/config.json',
    [string]$LogFile = 'D:\HBFidea\自动实验\archive-client.log'
)
$ErrorActionPreference = 'Stop'
$logDirectory = Split-Path -Parent $LogFile
if (-not (Test-Path -LiteralPath $logDirectory)) {
    New-Item -ItemType Directory -Path $logDirectory | Out-Null
}
$wslProgram = Join-Path $env:SystemRoot 'System32\wsl.exe'
$wslArguments = @(
    '-d', $Distribution, '--exec', '/usr/bin/env',
    'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'NUMEXPR_NUM_THREADS=1',
    '/usr/bin/nice', '-n', '10', '/usr/bin/taskset', '-c', '4', '/usr/bin/python3',
    $Client, 'client', '--config', $Config
)
# Native stderr can include WSL startup warnings; preserve its real exit code.
$ErrorActionPreference = 'Continue'
& $wslProgram @wslArguments >> $LogFile 2>&1
$nativeExitCode = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
exit $nativeExitCode

