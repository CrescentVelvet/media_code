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
BASE="${E6_2_BASE:-/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4/stage1_e6_2_r0}"   # 2026-12-26 起训练输出在共享目录
SHARE="${SHARE_ROOT:-/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4}"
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
    tot=$(grep -m1 -oE "^ *stop_steps: *[0-9]+" "$d"/e6_2_formal_*.yaml 2>/dev/null | grep -oE "[0-9]+$"); tot=${tot:-60000}
    se=0; b=$(basename "$log" 2>/dev/null); ts=${b#formal_}     # 日志名 formal_YYYYMMDD_HHMMSS.log → 开训时刻
    if [[ "$ts" =~ ^([0-9]{8})_([0-9]{4}) ]]; then
      se=$(date -d "${BASH_REMATCH[1]:0:4}-${BASH_REMATCH[1]:4:2}-${BASH_REMATCH[1]:6:2} ${BASH_REMATCH[2]:0:2}:${BASH_REMATCH[2]:2:2}" +%s 2>/dev/null || echo 0)
    fi
    echo "$name|${step:-?}|$nck|$(basename "${ck:-none}")|${age}s|${st:-running/none}|$se|$tot|$(date +%s)"
  done
  echo "##LAUNCH"
  [ -f "$BASE/logs/a1_launch_status.txt" ] && tail -1 "$BASE/logs/a1_launch_status.txt"
  echo "alive=$(pgrep -fc 13_e6_2_a1_launch 2>/dev/null || echo 0)"
  echo "##MIGRATE"
  nrs=$(pgrep -xc rsync 2>/dev/null || true); nrs=${nrs:-0}
  for t in tier1 tier2; do
    s="$SHARE/_migrate/$t.status"; [ -f "$s" ] || continue
    run=$(ps -eo args | grep -cE "^bash .*(tmp_migrate_t1|15_migrate_to_share)\.sh $t")
    echo "sum|$t|$(grep -c ' DONE ' "$s")|$(grep -c ' FAIL' "$s")|$(grep -c ' END ' "$s")|$run|$nrs"
    # 只有「该 tier 的迁移脚本在跑 + 系统里有 rsync + 日志 5 分钟内还在写」才算进行中；
    # 否则日志末端的百分比是上次被 SIGTERM 打断的残值（任务已交给 prio 切块补拷或早已完成），不能当进度显示
    [ "$run" -ge 1 ] && [ "$nrs" -ge 1 ] || continue
    now=$(date +%s)
    for f in "$SHARE/_migrate/$t"/*.log; do
      [ -f "$f" ] || continue
      age=$(( now - $(stat -c %Y "$f" 2>/dev/null || echo 0) ))
      [ "$age" -le 300 ] || continue
      p=$(tail -c 600 "$f" | tr '\r' '\n' | grep -oE '[0-9]+%' | tail -1 | tr -d %)
      [ -n "$p" ] && [ "$p" -gt 0 ] && [ "$p" -lt 100 ] && echo "ent|$t|$p|$(basename "$f" .log)"
    done
  done
  # 尾段切块补拷（prio）不在 tier1/tier2.status 里，单独报一行，否则「迁移结束」在监控里看不到尽头
  ps="$SHARE/_migrate/prio.status"
  if [ -f "$ps" ]; then
    last=$(tail -1 "$ps")
    if echo "$last" | grep -qE ' END ' && [ "$nrs" -eq 0 ]; then pst=done; else pst=running; fi
    echo "prio|$pst|$last"
  fi
  echo "##END"
}
if [ "$ONCE" = "1" ]; then frame; else while true; do frame; sleep "$INTERVAL"; done; fi
'@
$remote = $remote.Replace('__ONCE__', $frames).Replace('__INTERVAL__', $Interval).Replace('__HISTORY__', $History).Replace('__MY__', $myUsers)

function Convert-GpuCount([string]$s) { if ($s -match 'gres/gpu:?\w*:(\d+)') { [int]$Matches[1] } elseif ($s -match 'gpu[:\w]*:(\d+)') { [int]$Matches[1] } else { 0 } }
function Get-DispWidth([string]$s) {   # 控制台里 CJK 字符占 2 格；Format-Table 不处理这一点，所以自己算宽度对齐
    $w = 0; foreach ($ch in $s.ToCharArray()) { $c = [int]$ch; if ($c -ge 0x1100 -and -not ($c -ge 0xFF61 -and $c -le 0xFF9F)) { $w += 2 } else { $w += 1 } }; $w
}
function Out-Table($rows, [string[]]$cols) {   # 按显示宽度手动对齐：表头、分隔线、各行右补空格
    if (-not $rows -or $rows.Count -eq 0) { return }
    $w = @{}; foreach ($c in $cols) { $w[$c] = Get-DispWidth $c; foreach ($r in $rows) { $v = "$($r.$c)"; if ((Get-DispWidth $v) -gt $w[$c]) { $w[$c] = Get-DispWidth $v } } }
    $line = ''; foreach ($c in $cols) { $line += $c + (' ' * ($w[$c] - (Get-DispWidth $c) + 2)) }; Write-Host $line
    $line = ''; foreach ($c in $cols) { $line += ('-' * $w[$c]) + '  ' }; Write-Host $line -ForegroundColor DarkGray
    foreach ($r in $rows) {
        $line = ''; $first = $true
        foreach ($c in $cols) { $v = "$($r.$c)"; $cell = $v + (' ' * ($w[$c] - (Get-DispWidth $v) + 2)); Write-Host $cell -NoNewline }
        Write-Host ''
    }
    $line = ''; foreach ($c in $cols) { $line += ('-' * $w[$c]) + '  ' }; Write-Host $line -ForegroundColor DarkGray   # 表尾分隔线
}
function Format-Hours([double]$h) { if ($h -ge 48) { '{0:0.0} 天' -f ($h / 24) } elseif ($h -ge 1) { '{0:0.0} h' -f $h } else { '{0:0} min' -f ($h * 60) } }
function Format-TqdmClock([double]$sec) {   # tqdm 式计时：>=1h 用 H:MM:SS，否则 MM:SS
    if ($sec -lt 0 -or [double]::IsNaN($sec)) { return '?' }
    $s = [int][math]::Round($sec); $h = [int]($s / 3600); $m = [int](($s % 3600) / 60); $ss = $s % 60
    if ($h -gt 0) { '{0}:{1:00}:{2:00}' -f $h, $m, $ss } else { '{0:00}:{1:00}' -f $m, $ss }
}
function Get-FittedLabel([string]$s, [int]$max) {   # 按显示宽度截断，超长补省略号（CJK 占 2 格）
    if ((Get-DispWidth $s) -le $max) { return $s }
    $out = ''
    foreach ($ch in $s.ToCharArray()) {
        if ((Get-DispWidth ($out + $ch + '…')) -gt $max) { break }
        $out += $ch
    }
    return $out + '…'
}
function Write-TqdmBar {   # tqdm 风格进度条： label 27%|██████▍░░░░░░░░░| 16200/60000 [1:23:45<3:42:10, 1.08it/s]
    param(
        [string]$Label = '', [int]$LabelWidth = 0,
        [double]$Pct = 0, [int]$Width = 30,
        [string]$Stats = '',
        [string]$BarColor = 'Green'
    )
    $Pct = [math]::Max(0.0, [math]::Min(1.0, $Pct))
    $eighths = ' ▏▎▍▌▋▊▉█'
    $eighthsTotal = [int][math]::Floor($Pct * $Width * 8)
    $full = [math]::Min($Width, [int][math]::Floor($eighthsTotal / 8))
    $part = if ($full -lt $Width) { $eighthsTotal % 8 } else { 0 }
    $fill = ('█' * $full)
    $emptyN = $Width - $full
    if ($part -gt 0) { $fill += $eighths[$part]; $emptyN -= 1 }
    $empty = ('░' * [math]::Max(0, $emptyN))
    if ($LabelWidth -gt 0) { $pad = ' ' * [math]::Max(0, $LabelWidth - (Get-DispWidth $Label) + 2) } else { $pad = '  ' }
    Write-Host ("   " + $Label + $pad) -NoNewline -ForegroundColor White
    Write-Host ("{0,3:0}%|" -f ($Pct * 100)) -NoNewline -ForegroundColor Cyan
    Write-Host $fill -NoNewline -ForegroundColor $BarColor
    Write-Host $empty -NoNewline -ForegroundColor DarkGray
    Write-Host '|' -NoNewline -ForegroundColor Cyan
    if ($Stats) { Write-Host (" " + $Stats) -NoNewline -ForegroundColor Gray }
    Write-Host ''
}
function To-Hours([string]$d) {   # 把 Slurm 时长（DAYS-HH:MM:SS 或 HH:MM:SS）换成小时
    if ($d -match '^(\d+)-(\d+):(\d+):(\d+)$') { return [int]$Matches[1]*24 + [int]$Matches[2] + [int]$Matches[3]/60 }
    if ($d -match '^(\d+):(\d+):(\d+)$') { return [int]$Matches[1] + [int]$Matches[2]/60 }
    return 0
}

function Show-Frame([string[]]$lines) {
    $sec = ''; $rows = @{ SUMMARY = @(); NODES = @(); JOBS = @(); HIST = @(); TRAIN = @(); LAUNCH = @(); MIGRATE = @() }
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
    Out-Table $nodeObjs @('节点', '状态', 'GPU已用', 'CPU已用', '内存已用G', '空闲内存G', '总内存G')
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
    if ($jobObjs) { Out-Table ($jobObjs | Sort-Object 状态, 我 -Descending) @('我', '作业号', '用户', '名称', '状态', '已运行', '时限', 'GPU', '节点或原因') }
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

    # ── A1 启动器（13 号）状态 ──
    if ($rows.LAUNCH.Count -gt 0) {
        # 同样不能过管道（数组的数组会被拆散），直接遍历
        $alive = '?'; $last = ''
        foreach ($e in $rows.LAUNCH) { if ($e[0] -match '^alive=') { $alive = $e[0] -replace 'alive=', '' } else { $last = $e -join ' ' } }
        $color = if ($alive -ne '0') { 'Green' } else { 'DarkYellow' }
        Write-Host ("🧪 A1 启动器（13 号）：后台进程 {0} 个   最近状态：{1}" -f $alive, $last) -ForegroundColor $color
    }

    # ── 迁移到共享目录（15 号）进度 ──
    if ($rows.MIGRATE.Count -gt 0) {
        Write-Host "📦 迁移到共享目录" -ForegroundColor Yellow
        # 注意：不能把 $rows.MIGRATE 直接送进管道再 Where-Object——管道会把「数组的数组」拆成单个字符串
        foreach ($m in $rows.MIGRATE) {
            if ($m[0] -ne 'sum') { continue }
            $tier = $m[1]; $state = if ([int]$m[5] -ge 1) { '复制中' } elseif ($m[4] -ne '0') { '已结束' } else { '未在运行' }
            $stateColor = if ($state -eq '复制中') { 'Green' } else { 'DarkGray' }
            Write-Host ("   {0}：{1}；完成标记 {2} 次、失败标记 {3} 次（重启过会重复计数）" -f $tier, $state, $m[2], $m[3]) -ForegroundColor $stateColor
            $ents = @(); foreach ($e in $rows.MIGRATE) { if ($e[0] -eq 'ent' -and $e[1] -eq $tier) { $ents += ,$e } }
            if ($ents.Count -gt 0) {
                $labelW = [math]::Max(10, [math]::Min(34, [int](($ents | ForEach-Object { Get-DispWidth $_[3] } | Measure-Object -Maximum).Maximum)))
                foreach ($e in ($ents | Select-Object -First 8)) {
                    $p = 0.0; [void][double]::TryParse("$($e[2])", [ref]$p)
                    Write-TqdmBar -Label (Get-FittedLabel $e[3] $labelW) -LabelWidth $labelW -Pct ($p / 100.0) -Width 30 -BarColor 'Green'
                }
                if ($ents.Count -gt 8) { Write-Host ("     … 还有 {0} 个条目进行中" -f ($ents.Count - 8)) -ForegroundColor DarkGray }
            }
        }
        foreach ($pr in $rows.MIGRATE) {
            if ($pr[0] -ne 'prio') { continue }
            $pst = if ($pr[1] -eq 'done') { '已结束' } else { '进行中' }
            $pColor = if ($pr[1] -eq 'done') { 'DarkGray' } else { 'Green' }
            Write-Host ("   尾段切块补拷（prio）：{0}   最后记录 {1}" -f $pst, $pr[2]) -ForegroundColor $pColor
        }
        Write-Host "   共享目录下 _migrate/<tier>.status 是状态文件，_migrate/<tier>/*.log 与 _migrate/prio/*.log 是各条目的 rsync 日志" -ForegroundColor DarkGray
    }

    # ── 训练进度 ──
    if ($rows.TRAIN.Count -gt 0) {
        Write-Host "🏋️  训练进度（E6_2_BASE 下的 formal_* 运行）" -ForegroundColor Yellow
        $labelW = [math]::Max(8, [math]::Min(28, [int](($rows.TRAIN | ForEach-Object { Get-DispWidth $_[0] } | Measure-Object -Maximum).Maximum)))
        foreach ($t in $rows.TRAIN) {
            $name = $t[0]; $step = 0; [void][int]::TryParse("$($t[1])", [ref]$step)
            $total = 60000; [void][int]::TryParse("$($t[7])", [ref]$total)
            $start = 0L; [void][long]::TryParse("$($t[6])", [ref]$start); $now = 0L; [void][long]::TryParse("$($t[8])", [ref]$now)
            $pct = if ($total -gt 0) { [math]::Min(1.0, $step / [double]$total) } else { 0 }
            $finished = ("$($t[5])" -match 'finished=1')
            $elapsed = if ($start -gt 0 -and $now -gt $start) { $now - $start } else { 0 }
            $rate = if ($elapsed -gt 0 -and $step -gt 0) { $step / $elapsed } else { 0 }
            $rateTxt = if ($rate -ge 1) { '{0:0.00}it/s' -f $rate } elseif ($rate -gt 0) { '{0:0.00}s/it' -f (1.0 / $rate) } else { '' }
            $stats = ''
            if ($finished) {
                $stats = if ($elapsed -gt 0) { '{0}/{1} [{2}, {3}]' -f $step, $total, (Format-TqdmClock $elapsed), $rateTxt } else { '{0}/{1}' -f $step, $total }
            } elseif ($start -gt 0 -and $step -gt 50 -and $rate -gt 0) {
                $stats = '{0}/{1} [{2}<{3}, {4}]' -f $step, $total, (Format-TqdmClock $elapsed), (Format-TqdmClock (($total - $step) / $rate)), $rateTxt
            }
            Write-TqdmBar -Label (Get-FittedLabel $name $labelW) -LabelWidth $labelW -Pct $pct -Width 30 -Stats $stats -BarColor $(if ($finished) { 'Green' } else { 'Cyan' })
            $line = "      "
            if ($finished) {
                $line += ("已完成（{0}）   每步 {1:0.00} s   总耗时 {2}" -f $t[5], (($now - $start) / [math]::Max($step, 1)), (Format-Hours (($now - $start) / 3600.0)))
            } elseif ($start -gt 0 -and $step -gt 50) {
                $elapsedH = ($now - $start) / 3600.0
                $sps = ($now - $start) / $step
                $remainH = ($total - $step) * $sps / 3600.0
                $eta = [DateTimeOffset]::FromUnixTimeSeconds($now + [long](($total - $step) * $sps)).LocalDateTime
                $line += ("已耗时 {0}   每步 {1:0.00} s   预计还需 {2}   预计完成 {3:MM-dd HH:mm}（本机时间）" -f (Format-Hours $elapsedH), $sps, (Format-Hours $remainH), $eta)
            } else { $line += "刚启动，步数太少，暂不估算" }
            Write-Host $line -ForegroundColor Green
            Write-Host ("      权重 {0} 档，最新 {1}   日志 {2} 前更新   状态 {3}" -f $t[2], $t[3], $t[4], $t[5]) -ForegroundColor DarkGray
        }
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
