<#
.SYNOPSIS
  27 号：从 hq_h100 拉取单个文件（单连接流式 + 断点续传 + 退避），本机 PowerShell 运行。

.DESCRIPTION
  背景（2026-12-29）：跳板机 sshd 开启来源惩罚（PerSourcesPenalties），握手失败累积会被临时拒绝。
  早期临时脚本（$env:TEMP\dl_*.ps1）按 256 MB 分块、每块新建一条 ssh，断线后每 120 s 重试一次；
  3 路并行时一天产生 1000+ 次登录，一旦链路抖动就会连续握手失败、叠加惩罚。
  本脚本每个文件只维持一条 ssh 连接（远端 `tail -c +N` 从本地已有字节处续传），
  连接断了才重连，并按 15→30→60→120→300 s 退避，不制造握手风暴。

.EXAMPLE
  .\dubai_h100\27_pull_h100_file.ps1 -Remote /share_data/.../ckpt_0000000000040000.pt -Out D:\dataset\_tmp_dl_e6_2\A5\ckpt_0000000000040000.pt
  .\dubai_h100\27_pull_h100_file.ps1 -Remote ... -Out ... -Expect <sha256>
#>
param(
    [Parameter(Mandatory)][string]$Remote,
    [Parameter(Mandatory)][string]$Out,
    [string]$Host_ = 'hq_h100',
    [string]$Expect = '',
    [int]$MaxRetry = 40,
    [int]$BackoffSec = 15
)
$ErrorActionPreference = 'Stop'

function Get-RemoteSize {
    param([int]$Tries = 6)
    for ($i = 1; $i -le $Tries; $i++) {
        $s = & ssh -n -o BatchMode=yes -o ConnectTimeout=20 $Host_ "stat -c %s '$Remote'" 2>$null
        $s = ("$s" -replace '\s', '')
        if ($s -match '^\d+$') { return [int64]$s }
        Start-Sleep -Seconds ([math]::Min(60, 5 * $i))
    }
    return -1
}

$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
$part = "$Out.part"
$errLog = "$Out.ssh.err"

$size = Get-RemoteSize
if ($size -lt 0) { throw "取不到远端大小（$Remote），检查 ssh $Host_ 与路径" }
Write-Host ("远端 {0} bytes  ({1:0.0} MB)" -f $size, ($size / 1MB))

if (Test-Path $Out) {
    $cur = (Get-Item $Out).Length
    if ($cur -eq $size) {
        if ($Expect) {
            $h = (Get-FileHash $Out -Algorithm SHA256).Hash.ToLower()
            if ($h -ne $Expect.ToLower()) { throw "本地文件大小对但 sha256 不符：$h" }
        }
        Write-Host "已存在且大小一致，跳过：$Out"
        exit 0
    }
    if ($cur -lt $size -and -not (Test-Path $part)) { Move-Item $Out $part }
    elseif ($cur -gt $size) { Remove-Item $Out -Force }
}

$retry = 0
$backoff = $BackoffSec
while ($true) {
    $off = 0L
    if (Test-Path $part) { $off = (Get-Item $part).Length }
    if ($off -gt $size) { Remove-Item $part -Force; $off = 0L }
    if ($off -eq $size) { break }

    $c1 = $off + 1
    Write-Host ("连接 {0}：从字节 {1} 续传（{2:0.0}/{3:0.0} MB）" -f $Host_, $off, ($off / 1MB), ($size / 1MB))
    $cmd = "ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 $Host_ `"tail -c +$c1 '$Remote'`" >> `"$part`" 2>> `"$errLog`""
    cmd /c $cmd | Out-Null

    $now = 0L
    if (Test-Path $part) { $now = (Get-Item $part).Length }
    if ($now -ge $size) { break }
    if ($now -le $off) {
        $retry++
        if ($retry -gt $MaxRetry) { throw "连续 $retry 次没有进展，放弃（已到 $now/$size）；看 $errLog" }
        Write-Host ("  无进展（{0} 次），{1} s 后重试；err: {2}" -f $retry, $backoff, ((Get-Content $errLog -Tail 1 -ErrorAction SilentlyContinue) -join ' '))
        Start-Sleep -Seconds $backoff
        $backoff = [math]::Min(300, $backoff * 2)
    } else {
        $retry = 0
        $backoff = $BackoffSec
    }
}

if ($Expect) {
    $h = (Get-FileHash $part -Algorithm SHA256).Hash.ToLower()
    if ($h -ne $Expect.ToLower()) {
        Write-Host "❌ sha256 不符：got=$h expect=$($Expect.ToLower())" -ForegroundColor Red
        exit 2
    }
    Write-Host "✅ sha256 校验通过" -ForegroundColor Green
}
if (Test-Path $Out) { Remove-Item $Out -Force }
Move-Item $part $Out
Write-Host ("完成：{0}（{1:0.0} MB）" -f $Out, ((Get-Item $Out).Length / 1MB)) -ForegroundColor Green
