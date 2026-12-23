<#
103 号（Windows PowerShell）：构建 HAP → 装机 → 自动跑 B005 基准 → 取回 bench_latest.log（可选取回各段 dump）。

用法:
  pwsh finesplat/103_deploy_b005_hap.ps1                              # 构建 + 装机 + B005_BENCH(warmup 1, times 5) + 取日志
  pwsh finesplat/103_deploy_b005_hap.ps1 -SkipBuild                  # 跳过 hvigor（bundle 没变时）
  pwsh finesplat/103_deploy_b005_hap.ps1 -Target B005_DUMP -FetchDump   # 各段输出落盘并取回到 -OutDir
  pwsh finesplat/103_deploy_b005_hap.ps1 -Target PROBE               # 跑 bundle/b005/probe_list.txt 列出的探针
结果 JSON 在 $OutDir\bench_latest.log（runsMs / lastPartMs / lastLoadMs / outStats cos）。
#>
param(
    [string]$AppDir = "C:\code\LoopGS-BA-ondevice-harmonyos",
    [string]$DevEco = "D:\Program Files\Huawei\DevEco Studio",
    [string]$Serial = "9BH0226B24000407",
    [string]$Bundle = "com.loopgs.b005bench",
    [ValidateSet("B005_BENCH", "B005_BENCH_GPU", "B005_BENCH768", "B005_BENCH384", "B005_DUMP", "B005_DUMP_GPU", "B005_BENCH_GPU768", "B005_RECON", "PROBE")]
    [string]$Target = "B005_BENCH",
    [int]$Warmup = 1,
    [int]$Times = 5,
    [int]$TimeoutSec = 900,
    [string]$OutDir = "D:\dataset\测试数据\前馈重建训练结果\B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_20k\k9050_deploy_r256",
    [switch]$SkipBuild,
    [switch]$SkipInstall,
    [switch]$FetchDump,
    [ValidateSet("extreme", "default")]
    [string]$Perf = "extreme"
)
$ErrorActionPreference = "Stop"

$hdc = Join-Path $DevEco "sdk\default\openharmony\toolchains\hdc.exe"
# hvigor 要用 DevEco 自带的 node（系统 PATH 里的 node 版本不同，会 MODULE_NOT_FOUND）
$node = Join-Path $DevEco "tools\node\node.exe"
if (-not (Test-Path $node)) { $node = "node" }
$hvigorw = Join-Path $DevEco "tools\hvigor\bin\hvigorw.js"
$hap = Join-Path $AppDir "entry\build\default\outputs\default\entry-default-signed.hap"
$filesDir = "/data/app/el2/100/base/$Bundle/haps/entry/files"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not $SkipBuild) {
    Write-Host "🚀 [103] hvigor assembleHap"
    $env:DEVECO_SDK_HOME = Join-Path $DevEco "sdk"
    $env:JAVA_HOME = Join-Path $DevEco "jbr"
    $env:Path = "$(Join-Path $DevEco 'jbr\bin');$(Split-Path $node);$env:Path"
    Push-Location $AppDir
    try {
        & $node $hvigorw assembleHap --mode module -p product=default --no-daemon 2>&1 |
            Tee-Object -FilePath (Join-Path $OutDir "hvigor_build.log") | Select-Object -Last 15
        if ($LASTEXITCODE -ne 0) { throw "❌ hvigor 失败 rc=$LASTEXITCODE" }
    } finally { Pop-Location }
}
if (-not (Test-Path $hap)) { throw "❌ 找不到 HAP: $hap" }
Write-Host "  ✅ HAP $([math]::Round((Get-Item $hap).Length / 1MB)) MiB $hap"

if (-not $SkipInstall) {
    Write-Host "📦 [103] 安装到 $Serial"
    & $hdc -t $Serial install -r $hap
    if ($LASTEXITCODE -ne 0) { throw "❌ hdc install 失败" }
}

Write-Host "🎯 [103] 启动 $Target (warmup=$Warmup times=$Times)"
& $hdc -t $Serial shell "aa force-stop $Bundle" | Out-Null
# bundle 解包按"文件大小相同即跳过"，参考输出换内容不换大小时会被跳过 → 先删掉强制重解
& $hdc -t $Serial shell "rm -f $filesDir/b005/b005_ref_outputs.f32 $filesDir/b005/b005_ref.npz $filesDir/b005_768/b005_ref_outputs.f32 $filesDir/b005_768/b005_ref.npz" | Out-Null
& $hdc -t $Serial shell "aa start -a EntryAbility -b $Bundle --ps autoModel $Target --ps perf $Perf --pi warmup $Warmup --pi times $Times"

$log = Join-Path $OutDir "bench_latest.log"
$t0 = Get-Date
do {
    Start-Sleep -Seconds 10
    & $hdc -t $Serial file recv "$filesDir/bench_latest.log" $log 2>$null | Out-Null
    $done = (Test-Path $log) -and ((Get-Content $log -Raw) -match "\[AUTO_DONE\]") -and
            ((Get-Item $log).LastWriteTime -gt $t0.AddSeconds(-5))
    if (((Get-Date) - $t0).TotalSeconds -gt $TimeoutSec) { throw "❌ 超时 ${TimeoutSec}s，未见 [AUTO_DONE]；用 hdc hilog -x | Select-String B005Bench 看现场" }
} until ($done)

$jsonLine = Get-Content $log | Where-Object { $_ -like '{"ok"*' } | Select-Object -Last 1
if ($Target -eq "B005_RECON") {
    Get-Content $log | Where-Object { $_ -match "B005_RECON|error" } | Select-Object -Last 4 | ForEach-Object { Write-Host $_.Substring(0, [Math]::Min(400, $_.Length)) }
    Write-Host "🎉 Done. 日志: $log"
    return
}
if ($Target -eq "PROBE") {
    # PROBE 的日志是逐探针的文本行，输出在 files/b005/probe_out/<name>/out_0.bin，由 PC 侧与 ref 比 cos
    Get-Content $log | Where-Object { $_ -match "PROBE|error|Error" } | Select-Object -Last 12 | ForEach-Object { Write-Host $_ }
    $po = Join-Path $OutDir "probe_out"
    & $hdc -t $Serial file recv "$filesDir/b005/probe_out" "$po" | Out-Null
    Write-Host "✅ probe_out → $po"
    Write-Host "🎉 Done. 日志: $log"
    return
}
if (-not $jsonLine) { throw "❌ 日志里没有结果 JSON: $log" }
$json = $jsonLine | ConvertFrom-Json
if (-not $json.ok) { throw "❌ 真机返回失败: $json" }
Write-Host "⏱️ runsMs: $($json.runsMs -join ', ')  mean=$($json.meanMs) ms"
Write-Host "⏱️ lastPartMs(NPU 计算合计 $([math]::Round(($json.lastPartMs | Measure-Object -Sum).Sum)) ms): $($json.lastPartMs -join ', ')"
Write-Host "⏱️ lastLoadMs(加载合计 $([math]::Round(($json.lastLoadMs | Measure-Object -Sum).Sum)) ms): $($json.lastLoadMs -join ', ')"
if ($json.lastIoMs) { Write-Host "⏱️ lastIoMs(CPU 搬运合计 $([math]::Round(($json.lastIoMs | Measure-Object -Sum).Sum)) ms): $($json.lastIoMs -join ', ')" }
foreach ($s in $json.outStats) { Write-Host ("🎯 {0,-9} cos={1} mae={2} nans={3}" -f $s.name, $s.cos, $s.mae, $s.nans) }

if ($FetchDump) {
    $dumpDir = Join-Path $OutDir "device_dump"
    New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
    Get-ChildItem $dumpDir -Filter "dump_*.f32" | Remove-Item -Force
    # 逐个拉 dump_*.f32 到 device_dump/ 根（102 号按此路径读）
    & $hdc -t $Serial shell "ls $filesDir/b005" | ForEach-Object {
        $f = $_.ToString().Trim()
        if ($f -like "dump_*.f32") { & $hdc -t $Serial file recv "$filesDir/b005/$f" "$dumpDir\$f" | Out-Null }
    }
    Write-Host "✅ dump → $dumpDir（下一步：WSL python finesplat/102_localize_b005_device.py --dump-dir ...）"
}
Write-Host "🎉 Done. 日志: $log"
