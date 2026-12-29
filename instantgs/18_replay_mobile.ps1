#requires -Version 7.0
# 已装实验包的 HarmonyOS 零售机。重跑会在场景库新增一个场景。
param(
    [Parameter(Mandatory)][ValidatePattern('^onestop_[0-9]+$')][string]$Capture,
    [Parameter(Mandatory)][string]$OutDir,
    [Parameter(Mandatory)][string]$Serial,
    [string]$DevEco = 'D:\Program Files\Huawei\DevEco Studio',
    [int]$TimeoutSec = 300,
    [int]$Pairs = 0,
    [switch]$DumpInput
)
$ErrorActionPreference = 'Stop'
$hdc = Join-Path $DevEco 'sdk\default\openharmony\toolchains\hdc.exe'
$bundle = 'com.loopgs.b005bench'
$files = "/data/app/el2/100/base/$bundle/haps/entry/files"
$remote = "$files/bench_latest.log"
$probe = & $hdc -t $Serial shell "test -f $files/work_tmp/$Capture/ar_frames_meta.bin && echo CAPTURE_OK"
if ($probe -notmatch 'CAPTURE_OK') { throw "找不到 AR 采集 $Capture" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$log = Join-Path $OutDir 'bench_latest.log'
& $hdc -t $Serial shell "aa force-stop $bundle" | Out-Null
$old = & $hdc -t $Serial shell "stat -c %y $remote 2>/dev/null"
$dumpArg = if ($DumpInput) { " --ps dump_igs_input true" } else { "" }
$pairsArg = if ($Pairs -gt 0) { " --pi igs_pairs $Pairs" } else { "" }
& $hdc -t $Serial shell "aa start -a EntryAbility -b $bundle --ps autoModel INSTANTGS_REPLAY --ps inputs $Capture$dumpArg$pairsArg"
$timer = [Diagnostics.Stopwatch]::StartNew()
while ($true) {
    if ($timer.Elapsed.TotalSeconds -gt $TimeoutSec) { throw "未收到 AUTO_DONE，请检查 $log 和 hilog" }
    Start-Sleep -Seconds 2
    $stamp = & $hdc -t $Serial shell "stat -c %y $remote 2>/dev/null"
    if (!$stamp -or $stamp -eq $old) { continue }
    & $hdc -t $Serial file recv $remote $log | Out-Null
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $log)) { continue }
    $lines = Get-Content -LiteralPath $log -Encoding utf8
    if ($lines -match '\[AUTO_DONE\]') { break }
}
$result = $lines | Where-Object { $_ -match '^\[IGS_RESULT\]' } | Select-Object -Last 1
$wall = $lines | Where-Object { $_ -match '^\[IGS_WALL\]' } | Select-Object -Last 1
Write-Output $result
Write-Output $wall
if (!$result -or !$wall) { throw "回放未完成，见 $log" }
$stats = ($result -replace '^\[IGS_RESULT\] ','') | ConvertFrom-Json
$viewer = ($wall -replace '^.* viewer=','') | ConvertFrom-Json
if (!$stats.ok -or !$viewer.ok -or $stats.numPosedViews -lt 10 -or $stats.numSplats -lt 1) {
    throw "优化或查看器加载失败，见 $log"
}
& $hdc -t $Serial file recv "$files/work_tmp/$Capture/igs_report.json" (Join-Path $OutDir 'igs_report.json') | Out-Null
if ($LASTEXITCODE -ne 0) { throw '未取到前端报告' }
if ($DumpInput) {
    $dump = Join-Path $OutDir 'igs_mobile_input.bin'
    & $hdc -t $Serial file recv "$files/work_tmp/$Capture/igs_mobile_input.bin" $dump | Out-Null
    if ($LASTEXITCODE -ne 0) { throw '未取到 igs_mobile_input.bin' }
}
