<#
.SYNOPSIS
  迪拜 H100（经 VPS 跳板）集群监控：本机 PowerShell 运行，经 ssh hq_h100 查 Slurm 与训练进度。
.EXAMPLE
  .\dubai_h100\11_cluster_monitor.ps1                # 看一次
  .\dubai_h100\11_cluster_monitor.ps1 -Watch         # 持续刷新（默认 60 秒一帧，整段时间只用一条 ssh 连接）
  .\dubai_h100\11_cluster_monitor.ps1 -Watch -Interval 30 -History 3
.NOTES
  - 本账号在 Slurm 里可能显示为 00950754 或 hq_gsced_sc_qm54ret4，两个名字都算「我的作业」（README §4.1）。
  - 作业在隐藏分区里，按作业号查会报 Invalid job id；这里用 squeue 全量列表再按用户名筛选。
  - 节点的 GPU/CPU/内存占用来自 scontrol（AllocTRES），不进计算节点，不占卡。
#>
[CmdletBinding()]
param(
    [switch]$Watch,
    [int]$Interval = 60,
    [int]$History = 0      # >0 时追加显示最近 N 小时的作业历史（sacct）
)

$ErrorActionPreference = 'Stop'
$sshTarget = if ($env:H100_SSH) { $env:H100_SSH } else { 'hq_h100' }
$myUsers = '00950754,hq_gsced_sc_qm54ret4'
$frames = if ($Watch) { 0 } else { 1 }     # 0 = 无限
$script:stamp = ''

# 远端脚本：只读查询，输出「块名 + 竖线分隔」的文本，由下面的 PowerShell 解析成表格。
$remote = @'
ONCE="__ONCE__"; INTERVAL="__INTERVAL__"; HISTORY="__HISTORY__"; MY="__MY__"
BASE="${E6_2_BASE:-/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/stage1_e6_2_r0}"
frame() {
  echo "##SUMMARY|$(date -u +%F' '%T) UTC"
  sinfo -s -h -o "%P|%a|%l|%D|%T" | sed 's/\*//'
  echo "##NODES"
  sinfo -N -h -o "%N|%T|%C|%m|%e" | while IFS='|' read -r n st cpu mem free; do
    g=$(scontrol show node "$n" -o 2>/dev/null | tr ' ' '\n' | grep '^AllocTRES=' | grep -oE 'gres/gpu=[0-9]+' | cut -d= -f2)
    a=$(scontrol show node "$n" -o 2>/dev/null | tr ' ' '\n' | grep '^AllocMem=' | cut -d= -f2)
    echo "$n|${st}|${cpu}|${mem}|${free}|${g:-0}|${a:-0}"
  done
  echo "##JOBS"
  squeue -h -t R,PD -o "%i|%u|%j|%T|%M|%l|%b|%N|%r|%Q"
  echo "##HIST"
  if [ "$HISTORY" -gt 0 ]; then
    for u in $(echo "$MY" | tr ',' ' '); do   # sacct 一次只认一个用户名，且对查不到的名字直接报错
      sacct -u "$u" -S "now-$HISTORYhours" -X -n -o JobID,JobName%28,State%12,Elapsed,End 2>/dev/null | sed 's/  */|/g'
    done
  fi
  echo "##TRAIN"
  for d in "$BASE"/formal_*_8gpu_b*; do
    [ -d "$d" ] || continue
    name=$(basename "$d"); log=$(ls -t "$d"/formal_*.log 2>/dev/null | head -1)
    step=$(grep -aoE "Forward step: +[0-9]+" "$log" 2>/dev/null | tail -1 | grep -oE "[0-9]+")
    nck=$(ls -1 "$d"/ckpt_formal/ckpt_*.pt 2>/dev/null | wc -l)
    ck=$(ls -1 "$d"/ckpt_formal/ckpt_*.pt 2>/dev/null | sort | tail -1)
    age=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || echo 0) ))
    st=$(grep -oE "finished=[01]|rc=[0-9]+" "$d"/run_status_formal.txt 2>/dev/null | tr '\n' ' ')
    echo "$name|${step:-?}|$nck|$(basename "${ck:-none}")|${age}s|${st:-running/none}"
  done
  echo "##END"
}
if [ "$ONCE" = "1" ]; then frame; else while true; do frame; sleep "$INTERVAL"; done; fi
'@
$remote = $remote.Replace('__ONCE__', $frames).Replace('__INTERVAL__', $Interval).Replace('__HISTORY__', $History).Replace('__MY__', $myUsers)

function Convert-GpuCount([string]$s) { if ($s -match 'gres/gpu:?\w*:(\d+)') { [int]$Matches[1] } elseif ($s -match 'gpu[:\w]*:(\d+)') { [int]$Matches[1] } else { 0 } }
function To-Hours([string]$d) {   # 把 Slurm 时长（DAYS-HH:MM:SS 或 HH:MM:SS）换成小时
    if ($d -match '^(\d+)-(\d+):(\d+):(\d+)$') { return [int]$Matches[1]*24 + [int]$Matches[2] + [int]$Matches[3]/60 }
    if ($d -match '^(\d+):(\d+):(\d+)$') { return [int]$Matches[1] + [int]$Matches[2]/60 }
    return 0
}

function Show-Frame([string[]]$lines) {
    $sec = ''; $rows = @{ SUMMARY = @(); NODES = @(); JOBS = @(); HIST = @(); TRAIN = @() }
    foreach ($l in $lines) {
        if ($l -match '^##(\w+)') { $sec = $Matches[1]; if ($sec -eq 'SUMMARY' -and $l -match '\|(.+)$') { $script:stamp = $Matches[1] }; continue }
        if ($l -and $sec) { $rows[$sec] += ,($l -split '\|') }
    }
    try { Clear-Host } catch { }   # 重定向输出时没有控制台句柄，清屏会抛异常，忽略即可
    Write-Host "🖥  迪拜 H100 集群  $script:stamp   （经 $sshTarget；Ctrl+C 退出）" -ForegroundColor Cyan
    if ($rows.SUMMARY.Count -gt 0) {
        $s0 = $rows.SUMMARY[0]
        $states = ($rows.SUMMARY | ForEach-Object { "$($_[3])×$($_[4] -replace '-', '')" }) -join '，'
        Write-Host ("   分区 {0}  {1}  单作业最长时限 {2}  节点状态：{3}" -f $s0[0], $s0[1], $s0[2], $states)
    }

    # ── 节点 ──
    $nodeObjs = foreach ($n in $rows.NODES) {
        $cpu = $n[2] -split '/'
        [pscustomobject]@{
            节点 = $n[0]; 状态 = ($n[1] -replace '-', ''); 'GPU已用' = "$($n[5])/8"
            'CPU已用' = "$($cpu[0])/$($cpu[3])"; '内存已用G' = [int]([double]$n[6] / 1024)   # %C = 已用/空闲/其他/总数
            '空闲内存G' = [int]([double]$n[4] / 1024); '总内存G' = [int]([double]$n[3] / 1024)
        }
    }
    Write-Host "`n📦 节点" -ForegroundColor Yellow
    $nodeObjs | Format-Table -AutoSize | Out-String -Width 160 | Write-Host
    $freeFull = @($nodeObjs | Where-Object { $_.'GPU已用' -eq '0/8' }).Count

    # ── 作业 ──
    $my = $myUsers.Split(',')
    $jobObjs = foreach ($j in $rows.JOBS) {
        [pscustomobject]@{
            我 = if ($my -contains $j[1]) { '*' } else { '' }; 作业号 = $j[0]; 用户 = $j[1]; 名称 = $j[2]
            状态 = $j[3]; 已运行 = $j[4]; 时限 = $j[5]; GPU = (Convert-GpuCount $j[6])
            节点或原因 = if ($j[7] -and $j[7] -ne 'No') { $j[7] } else { $j[8] }
        }
    }
    $running = @($jobObjs | Where-Object 状态 -eq 'RUNNING'); $pending = @($jobObjs | Where-Object 状态 -eq 'PENDING')
    $myRun = @($running | Where-Object 我 -eq '*'); $myPend = @($pending | Where-Object 我 -eq '*')
    Write-Host ("📋 作业：运行 {0}（我的 {1}）   排队 {2}（我的 {3}）   整机 8 卡空闲节点：{4}" -f $running.Count, $myRun.Count, $pending.Count, $myPend.Count, $freeFull) -ForegroundColor Yellow
    if ($jobObjs) { $jobObjs | Sort-Object 状态, 我 -Descending | Format-Table -AutoSize | Out-String -Width 200 | Write-Host }
    # 训练步速：最新步 / 已运行时长 → 剩余时间（60K 步）；只对能在 TRAIN 里对上的 formal 作业使用
    $stepOf = @{}
    foreach ($t in $rows.TRAIN) { if ($t[1] -match '^\d+$') { $stepOf[$t[0]] = [int]$t[1] } }
    $need8 = @($myPend | Where-Object GPU -eq 8)
    if ($need8.Count -gt 0 -and $freeFull -eq 0) {
        $cands = foreach ($r in $running) {
            if ($r.GPU -ne 8) { continue }
            $rem = (To-Hours $r.时限) - (To-Hours $r.已运行); $how = '按时限'
            foreach ($k in $stepOf.Keys) {   # 运行中的 formal 作业名形如 e6_2_formal，TRAIN 行形如 formal_A2_8gpu_b1，按段名对不上时退回时限
                if ($r.我 -eq '*' -and $r.名称 -match 'formal' -and $stepOf[$k] -gt 200) {
                    $rem = (To-Hours $r.已运行) * (60000 - $stepOf[$k]) / $stepOf[$k]; $how = '按步速'; break
                }
            }
            [pscustomobject]@{ 作业 = $r.作业号; 名称 = $r.名称; 剩余小时 = [math]::Round($rem, 1); 依据 = $how }
        }
        if ($cands) { $e = $cands | Sort-Object 剩余小时 | Select-Object -First 1
            Write-Host ("   ⏳ 我的 {0} 个 8 卡作业在排队；现在没有整机空闲，最早可能在约 {1} 小时后随作业 {2}（{3}，{4}估算）结束而开跑；若他人作业排在前面的会更久" -f $need8.Count, $e.剩余小时, $e.作业, $e.名称, $e.依据) -ForegroundColor DarkYellow }
    } elseif ($need8.Count -gt 0) { Write-Host "   ✅ 现在有空闲整机，我的排队作业应很快被调度" -ForegroundColor Green }

    # ── 训练进度 ──
    if ($rows.TRAIN.Count -gt 0) {
        Write-Host "🏋️  训练进度（E6_2_BASE 下的 formal_* 运行）" -ForegroundColor Yellow
        $trainObjs = foreach ($t in $rows.TRAIN) {
            [pscustomobject]@{ 运行 = $t[0]; 最新步 = $t[1]; 'ckpt数' = $t[2]; 最新ckpt = $t[3]; '日志距今' = $t[4]; 状态 = $t[5] }
        }
        $trainObjs | Format-Table -AutoSize | Out-String -Width 160 | Write-Host
    }
    if ($rows.HIST.Count -gt 0) {
        Write-Host "🕓 最近 $History 小时作业历史" -ForegroundColor Yellow
        $rows.HIST | ForEach-Object { ($_ -join '  ') } | Write-Host
    }
    Write-Host ("刷新间隔 {0}s   本机时间 {1}" -f $Interval, (Get-Date -Format 'HH:mm:ss')) -ForegroundColor DarkGray
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
# 不能用 `bash -s` 直接从标准输入执行：脚本里的 Slurm 命令会把脚本的剩余内容当作自己的输入吃掉，跑到一半就结束。
# 改为：先 cat 成服务器 home 下的文件，再执行；仍是一条 ssh 连接，stdin 在写完后关闭。
$remotePath = '~/.hq_cluster_monitor_remote.sh'
$psi.FileName = 'ssh'; $psi.Arguments = "-o BatchMode=yes -o ConnectTimeout=25 $sshTarget `"cat > $remotePath && bash $remotePath`""
$psi.RedirectStandardInput = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.UseShellExecute = $false
$psi.StandardOutputEncoding = [Text.Encoding]::UTF8
$p = [System.Diagnostics.Process]::Start($psi)
$p.StandardInput.Write($remote.Replace("`r", '')); $p.StandardInput.Close()
$errTask = $p.StandardError.ReadToEndAsync()
$buf = New-Object System.Collections.Generic.List[string]
try {
    # 以「读到输出结束」为准，而不是以进程退出为准：单帧模式脚本 1～2 秒就跑完，进程退出时缓冲区里可能还有没读的行
    while ($true) {
        $l = $p.StandardOutput.ReadLine()
        if ($null -eq $l) { break }
        if ($l -eq '##END') { Show-Frame $buf.ToArray(); $buf.Clear(); if (-not $Watch) { break } }
        else { $buf.Add($l) }
    }
} finally {
    try { if (-not $p.HasExited) { $p.Kill() } } catch {}
    $err = $errTask.Result
    if ($err -and $err -notmatch 'Warning: Permanently added') { Write-Host "ssh: $($err.Trim())" -ForegroundColor Red }
}
