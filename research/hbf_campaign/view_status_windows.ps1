$ErrorActionPreference = 'Stop'
$wslProgram = Join-Path $env:SystemRoot 'System32\wsl.exe'
$arguments = @(
    '-d', 'Ubuntu-22.04', '--exec', '/usr/bin/python3',
    '/home/kyb/HBFidea/manager/autonomous_client/local_status.py',
    '--config', '/home/kyb/HBFidea/manager/autonomous_client/config.json',
    '--output-dir', '/mnt/d/HBFidea/自动实验/状态'
)
$ErrorActionPreference = 'Continue'
& $wslProgram @arguments
$nativeExitCode = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($nativeExitCode -ne 0) {
    Write-Host '读取进度失败。请检查网络、WSL和服务器连接；已有实验不会因此被停止。'
    Read-Host '按回车关闭'
    exit 1
}
Invoke-Item -LiteralPath 'D:\HBFidea\自动实验\状态\index.html'

