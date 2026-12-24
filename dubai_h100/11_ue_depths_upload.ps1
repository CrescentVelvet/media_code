<#
.SYNOPSIS
11 号：把本机 UE 417 组的 depths（24-bit 米制深度 png，79,796 张 ≈109 GiB）上传到迪拜 H100。

.DESCRIPTION
在 Windows PowerShell 7.4+ 里跑（WSL 的 NAT 网络当前连不上跳板机，且互操作未启用，所以不用 WSL rsync）。
用 Windows 自带的 ssh.exe（读 ~/.ssh/config，经 hq_jump 跳板）和 tar.exe，按 case 分块流式传输：
    tar -cf - -C <case> depths  |  ssh hq_h100 "tar -xf - -C <远程 case 目录>"
每个 case 传完在服务器核对 depth png 张数，一致则写 depths/_UPLOAD_DONE 标记；重跑时跳过已完成的 case，
断了只重传当前 case（≈260 MB）。token / 密码不涉及。

目录映射：本机 <UE_417>\<archive>\<case>\depths\*.png  →  服务器 $DATASETS_DIR/<DstSub>/<case>/depths\*.png

.EXAMPLE
.\11_ue_depths_upload.ps1 -Plan      # 只枚举本机 case、看已完成数，不传
.\11_ue_depths_upload.ps1            # 传输（可反复重跑，按 case 续传）
.\11_ue_depths_upload.ps1 -Verify    # 文件数 + 总字节对拍

耗时（2026-12-24 估）：链路 0.2～2 MB/s，按实测 0.94 MB/s 均 ≈33 h。建议训练读盘高峰之外跑，或与训练并行时
接受两边都变慢（链路是瓶颈，磁盘不是）。
#>
param(
    [switch]$Plan,
    [switch]$Verify,
    [string]$Src = "D:\dataset\训练数据\UE-20261214-417组",
    [string]$DstSub = "ue_20261214_417",
    [string]$DataSata = "/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4",
    [string]$Host_ = "hq_h100",
    [int]$MaxCases = 0,      # 只传前 N 个未完成的 case（测试用；0 = 全部）
    [int]$Retries = 5,
    [int]$BackoffSec = 30
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$Ssh = "C:\Windows\System32\OpenSSH\ssh.exe"
$Tar = "C:\Windows\System32\tar.exe"
if (-not (Test-Path -LiteralPath $Src)) { throw "缺源目录：$Src" }
$Remote = "$DataSata/datasets/$DstSub"

function Log($msg) { Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" }
function Remote([string]$cmd) {
    $out = & $Ssh -o ConnectTimeout=30 $Host_ $cmd 2>&1
    if ($LASTEXITCODE -ne 0) { throw "远端命令失败（exit $LASTEXITCODE）：$cmd`n$out" }
    return ($out | Out-String).Trim()
}
function Count-Depth($dir) {
    $n = 0; $b = 0L
    foreach ($f in [IO.Directory]::EnumerateFiles($dir, "depth_*.png", [IO.SearchOption]::TopDirectoryOnly)) {
        $n++; $b += ([IO.FileInfo]$f).Length
    }
    return @($n, $b)
}

# ── 枚举 case（archive 层拍平；同名 case 若出现在多个 archive 取名字最新的） ──
$cases = @{}
foreach ($arch in (Get-ChildItem -LiteralPath $Src -Directory | Sort-Object Name)) {
    foreach ($c in (Get-ChildItem -LiteralPath $arch.FullName -Directory)) {
        $d = Join-Path $c.FullName "depths"
        if (Test-Path -LiteralPath $d) { $cases[$c.Name] = $d }   # 后扫到的覆盖 = 名字更新的 archive
    }
}
if ($cases.Count -eq 0) { throw "源目录下没找到任何 <case>\depths" }

$localN = 0; $localB = 0L
$perCase = @{}
foreach ($k in $cases.Keys) { $c = Count-Depth $cases[$k]; $perCase[$k] = $c; $localN += $c[0]; $localB += $c[1] }
Log ("源：{0} 个 case，{1} 张 depth png，{2:N1} GiB → {3}:{4}" -f $cases.Count, $localN, ($localB / 1GB), $Host_, $Remote)

if ($Plan) { Log "（-Plan：未连接服务器）"; return }

Remote "mkdir -p '$Remote'" | Out-Null

if ($Verify) {
    $r = Remote "cd '$Remote' && find . -type f -name 'depth_*.png' -printf '%s\n' | awk '{n++; s+=`$1} END{print n+0, s+0}'"
    $rn, $rb = ($r -split '\s+')
    Log ("对拍：本地 {0} 张 / {1} B；远端 {2} 张 / {3} B" -f $localN, $localB, $rn, $rb)
    if ("$localN" -ne "$rn" -or "$localB" -ne "$rb") { throw "文件数或字节数不一致：重跑本脚本续传后再 -Verify" }
    Log "🎉 一致（文件数 + 总字节）"
    return
}

# ── 已完成标记（一次 ssh 取回所有标记） ──
$done = @{}
$marks = Remote "cd '$Remote' 2>/dev/null && ls -d */depths/_UPLOAD_DONE 2>/dev/null | cut -d/ -f1"
foreach ($m in ($marks -split "`n")) { if ($m.Trim()) { $done[$m.Trim()] = $true } }
Log ("远端已完成 {0} / {1} 个 case" -f $done.Count, $cases.Count)

$t0 = Get-Date; $sentB = 0L; $i = 0; $uploaded = 0; $fail = @()
foreach ($k in ($cases.Keys | Sort-Object)) {
    $i++
    if ($done.ContainsKey($k)) { continue }
    if ($MaxCases -gt 0 -and $uploaded -ge $MaxCases) { break }
    $n = $perCase[$k][0]; $ok = $false
    for ($try = 1; $try -le $Retries; $try++) {
        try {
            # PowerShell 7.4+ 两个原生程序之间的管道按字节流传递（不经对象管道），直接 tar | ssh
            $srcDir = Split-Path -Parent $cases[$k]
            $errTar = "$env:TEMP\ue_up_$i.tar.err"; $errSsh = "$env:TEMP\ue_up_$i.ssh.err"
            & $Tar -cf - -C $srcDir depths 2>$errTar | & $Ssh -o ConnectTimeout=30 $Host_ "mkdir -p '$Remote/$k' && tar -xf - -C '$Remote/$k'" 2>$errSsh
            if ($LASTEXITCODE -ne 0) { throw "tar|ssh 退出码 $LASTEXITCODE：$(Get-Content $errTar, $errSsh -Raw)" }
            $rn = Remote "find '$Remote/$k/depths' -maxdepth 1 -name 'depth_*.png' | wc -l"
            if ("$rn".Trim() -ne "$n") { throw "远端 $rn 张 ≠ 本地 $n 张" }
            Remote "touch '$Remote/$k/depths/_UPLOAD_DONE'" | Out-Null
            $ok = $true; break
        } catch {
            Log ("⚠️ [{0}/{1}] {2} 第 {3} 次失败：{4}" -f $i, $cases.Count, $k, $try, $_.Exception.Message)
            Start-Sleep -Seconds $BackoffSec
        }
    }
    if (-not $ok) { $fail += $k; Log "❌ 放弃 $k（已重试 $Retries 次，重跑本脚本会再试）"; continue }
    $sentB += $perCase[$k][1]; $uploaded++
    $el = (Get-Date) - $t0; $rate = if ($el.TotalSeconds -gt 0) { $sentB / 1MB / $el.TotalSeconds } else { 0 }
    $remainB = ($cases.Keys | Where-Object { -not $done.ContainsKey($_) } | ForEach-Object { $perCase[$_][1] } | Measure-Object -Sum).Sum - $sentB
    $etaH = if ($rate -gt 0) { $remainB / 1MB / $rate / 3600 } else { [double]::NaN }
    Log ("✅ [{0}/{1}] {2}（{3} 张，{4:N0} MB）  均速 {5:N2} MB/s  剩余 ≈{6:N1} h" -f $i, $cases.Count, $k, $n, ($perCase[$k][1] / 1MB), $rate, $etaH)
}

if ($fail.Count -gt 0) { Log ("⚠️ 完成，{0} 个 case 未传成功：{1}" -f $fail.Count, ($fail -join ', ')); exit 1 }
if ($MaxCases -gt 0) { Log ("🧪 -MaxCases 测试完成：本次上传 {0} 个 case，均速见上一行" -f $uploaded) }
else { Log ("🎉 全部 {0} 个 case 上传完成，用时 {1:N1} h" -f $cases.Count, ((Get-Date) - $t0).TotalHours) }
