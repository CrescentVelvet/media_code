<#
.SYNOPSIS
  迪拜 H100（经 VPS 跳板）集群监控：本机 PowerShell 运行，经 ssh hq_h100 查 Slurm 与训练进度。
.EXAMPLE
  .\dubai_h100\11_cluster_monitor.ps1                # 看一次
  .\dubai_h100\11_cluster_monitor.ps1 -Watch         # 持续刷新（默认 60 秒一帧，整段时间只用一条 ssh 连接）
  .\dubai_h100\11_cluster_monitor.ps1 -Watch -Interval 30 -History 24
  .\dubai_h100\11_cluster_monitor.ps1 -Full           # 展开权重和其他排队作业
.NOTES
  - 本账号在 Slurm 里可能显示为 00950754 或 hq_gsced_sc_qm54ret4，两个名字都算「我的作业」（README §4.1）。
  - 作业在隐藏分区里，按作业号查会报 Invalid job id；这里用 squeue 全量列表再按用户名筛选。
  - 节点的 GPU/CPU/内存占用来自 scontrol（AllocTRES），不进计算节点，不占卡。
#>
[CmdletBinding()]
param(
    [switch]$Watch,
    [ValidateRange(1, 2147483647)][int]$Interval = 60,
    [ValidateRange(0, 2147483647)][int]$History = 3,  # sacct 回看小时数，0 仅关闭记账查询，保留训练历史
    [switch]$Full
)

$ErrorActionPreference = 'Stop'
$sshTarget = if ($env:H100_SSH) { $env:H100_SSH } else { 'hq_h100' }
$myUsers = '00950754,hq_gsced_sc_qm54ret4'
$frames = if ($Watch) { 0 } else { 1 }     # 0 = 无限
$script:page = 0
$script:watchView = $null

# 远端脚本：只读查询，输出「块名 + 竖线分隔」的文本，由下面的 PowerShell 解析成表格。
$remote = @'
ONCE="__ONCE__"; INTERVAL="__INTERVAL__"; HISTORY="__HISTORY__"; MY="__MY__"
BASE="${E6_2_BASE:-/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4/stage1_e6_2_r0}"   # 2026-12-26 起训练输出在共享目录
frame() {
  echo "##SUMMARY|$(date -u +%F' '%T) UTC"
  sinfo -s -h -o "%P|%a|%l|%D|%T" | sed 's/\*//'
  echo "##NODES"
  # 每帧只查一次分配情况。查不到的节点保留未知值，不能当作整机空闲。
  local -A gpu mem_alloc
  while read -r row; do
    [[ "$row" =~ NodeName=([^[:space:]]+) ]] || continue
    n=${BASH_REMATCH[1]}
    [[ "$row" =~ AllocMem=([0-9]+) ]] && mem_alloc[$n]=${BASH_REMATCH[1]}
    [[ "$row" =~ AllocTRES=([^[:space:]]*) ]] || continue
    tres=${BASH_REMATCH[1]}
    gpu[$n]=0
    [[ "$tres" =~ gres/gpu=([0-9]+) ]] && gpu[$n]=${BASH_REMATCH[1]}
  done < <(scontrol show node -o)
  sinfo -N -h -o "%N|%T|%C|%m|%e" | while IFS='|' read -r n st cpu mem free; do
    echo "$n|$st|$cpu|$mem|$free|${gpu[$n]:-?}|${mem_alloc[$n]:-?}"
  done
  echo "##JOBS"
  # 作业表与日志关联共用一份快照，避免两次查询之间发生状态切换。
  if jobs=$(squeue -h -t R,PD -o "%i|%u|%j|%T|%M|%l|%b|%N|%r|%Q"); then
    printf '%s\n' "$jobs"
  else
    jobs=""
    echo "##QUEUE_ERROR"
  fi
  echo "##HIST"
  if [ "$HISTORY" -gt 0 ]; then
    for u in $(echo "$MY" | tr ',' ' '); do   # sacct 一次只认一个用户名，且对查不到的名字直接报错
      sacct -u "$u" -S "now-${HISTORY}hours" -X -n -P -o JobID,JobName,State,Elapsed,End 2>/dev/null
    done
  fi
  echo "##TRAIN"
  now=$(date +%s)
  # 正在运行的作业号（只取我的），用于识别刚开始、还没存权重的目录
  run_ids=$(awk -F'|' -v my="$MY" '$4=="RUNNING" && index(","my",",","$2","){print $1}' <<< "$jobs")
  # 旧版 05 号的指标日志没有作业号，按该作业 stdout 中打印的完整路径关联。
  local -A formal_ids
  for id in $run_ids; do
    [[ "$id" =~ ^[0-9]+$ ]] || continue
    for out in "$BASE"/logs/*_"$id".out; do
      [ -f "$out" ] || continue
      path=$(grep -aoE '[^[:space:]]+/formal_[0-9]+_[0-9]+\.log' "$out" | tail -1)
      [ -n "$path" ] && formal_ids[$path]=$id
    done
  done
  for d in "$BASE"/*/; do
    [ -d "$d" ] || continue
    d=${d%/}; name=${d##*/}
    case "$name" in *_smoke_*) continue ;; esac
    ckdir="$d"; [ -d "$d/ckpt_formal" ] && ckdir="$d/ckpt_formal"
    ckpts=("$ckdir"/ckpt_*.pt)
    nck=${#ckpts[@]}; [ -f "${ckpts[0]}" ] || nck=0
    sid=""; slog=""; mlog=""
    for id in $run_ids; do
      for f in "$d/train_$id.log" "$d/short-$id.log" "$d/job_$id.log"; do
        [ -f "$f" ] && { sid=$id; slog=$f; break 2; }
      done
    done
    for f in "$d"/formal_*.log; do
      [ -n "${formal_ids[$f]}" ] && { sid=${formal_ids[$f]}; mlog=$f; break; }
    done
    # 只列有训练权重落盘、或作业正在运行的目录；评测 / 冒烟 / 启动即崩的目录不入列
    [ "$nck" -gt 0 ] || [ -n "$sid" ] || continue
    if [ -z "$sid" ]; then
      slog=$(ls -t "$d"/train_[0-9]*.log "$d"/short-[0-9]*.log "$d"/job_[0-9]*.log 2>/dev/null | head -1)
    fi
    # 指标日志：含 Forward step 的最新一份。
    #   train.log  = A5 起的新布局（train_<jobid>.log 只是启动器 stdout）
    #   formal_*.log = 13 号旧布局
    if [ -z "$mlog" ]; then
      for f in $(ls -t "$d"/train.log "$d"/formal_*.log 2>/dev/null); do
        grep -aq "Forward step" "$f" 2>/dev/null && { mlog="$f"; break; }
      done
    fi
    step=""; sps=""
    if [ -n "$mlog" ]; then
      step=$(grep -aoE "Forward step: +[0-9]+" "$mlog" | tail -1 | grep -oE "[0-9]+")
      sps=$(grep -aoE "Iter time: *[0-9.]+" "$mlog" | tail -1 | grep -oE "[0-9.]+")
    fi
    pair=""; stopv=""
    if [ -n "$slog" ]; then
      # 18/22 号用 step=N/M，35 号用 N/M loss=。排除 s/step=1.8 和 worker 启动时的目标步数。
      pair=$(grep -aoE 'step=[0-9]+/[0-9]+|[0-9]+/[0-9]+ loss=' "$slog" | tail -1 | grep -oE '[0-9]+/[0-9]+')
      [ -z "$step" ] && step=${pair%%/*}
      [ -z "$step" ] && step=$(grep -av 'worker job=' "$slog" | grep -aoE '(^| )step=[0-9]+' | tail -1 | cut -d= -f2)
      stopv=$(grep -aoE 'worker job=[0-9]+ mode=[^ ]+ steps?=[0-9]+' "$slog" | tail -1 | grep -oE '[0-9]+$')
      [ -z "$stopv" ] && stopv=$(grep -aoE '(^| )stop=[0-9]+' "$slog" | tail -1 | cut -d= -f2)
    fi
    [ -n "$step" ] || [ -n "$sid" ] || continue
    tot=""
    [ -n "$pair" ] && tot=${pair##*/}
    [ -z "$tot" ] && [ -n "$stopv" ] && tot=$stopv
    if [ -z "$tot" ]; then   # 旧布局总步数在 yaml；新布局在 a5_run.yaml / snapshot/config.yaml
      for y in "$d"/a5_run.yaml "$d"/e6_2_formal_*.yaml "$d"/snapshot/config.yaml "$d"/ckpt_formal/config.yaml; do
        [ -f "$y" ] || continue
        v=$(grep -m1 -oE "^ *stop_steps: *[0-9]+" "$y" | grep -oE "[0-9]+$")
        [ -n "$v" ] && { tot=$v; break; }
      done
    fi
    st=$(grep -oE "finished=[01]" "$d"/run_status_formal.txt 2>/dev/null | tail -1)
    fin=0
    # A4 的 mode=train 之后还要过独立重载检查，不能用训练循环的 DONE 代替作业成功。
    [ -n "$slog" ] && grep -aqE '_DONE mode=(formal|short)|B3_DONE step=|_SHORT_DONE |完成 mode=' "$slog" && fin=1
    ls "$d"/*_DONE >/dev/null 2>&1 && fin=1
    if [ -z "$sid" ] && { [ "$fin" -eq 1 ] || [ "$st" = "finished=1" ]; }; then
      st="finished=1"; tot=$step   # 已结束的跑：终点步数就是实际总步数（yaml 里可能是完整 schedule）
    fi
    anclog="$mlog"; [ -z "$anclog" ] && anclog="$slog"
    mt=$(stat -c %Y "$anclog" 2>/dev/null || echo 0); age=$(( now - mt ))
    # 开训时刻：优先目录名尾部 _YYYYMMDD_HHMMSS（新布局），其次 formal_YYYYMMDD_HHMMSS.log，再退回「日志时刻 - step*每步耗时」
    start=0
    if [[ "$name" =~ _(20[0-9]{6})_([0-9]{6})$ ]]; then
      start=$(date -d "${BASH_REMATCH[1]:0:4}-${BASH_REMATCH[1]:4:2}-${BASH_REMATCH[1]:6:2} ${BASH_REMATCH[2]:0:2}:${BASH_REMATCH[2]:2:2}" +%s 2>/dev/null || echo 0)
    elif [ -n "$mlog" ]; then
      b=$(basename "$mlog"); ts=${b#formal_}
      [[ "$ts" =~ ^([0-9]{8})_([0-9]{4}) ]] && start=$(date -d "${BASH_REMATCH[1]:0:4}-${BASH_REMATCH[1]:4:2}-${BASH_REMATCH[1]:6:2} ${BASH_REMATCH[2]:0:2}:${BASH_REMATCH[2]:2:2}" +%s 2>/dev/null || echo 0)
    fi
    if [ "$start" -eq 0 ] && [ -n "$sps" ]; then start=$(awk -v m="$mt" -v s="$step" -v p="$sps" 'BEGIN{printf "%d", m - s*p}'); fi
    ck=none; [ "$nck" -gt 0 ] && ck=${ckpts[-1]##*/}
    logid=${slog%.log}; logid=${logid##*[_-]}
    echo "$name|$step|$nck|$ck|${age}s|$st|$start|$tot|$now|$sid|$logid"
  done
  echo "##LAUNCH"
  [ -f "$BASE/logs/a1_launch_status.txt" ] && tail -1 "$BASE/logs/a1_launch_status.txt"
  echo "alive=$(pgrep -fc '[1]3_e6_2_a1_launch' 2>/dev/null)"
  echo "##END"
}
# Bash 先读完整个 if，再让 Slurm 命令从 /dev/null 读，避免吃掉 bash -s 的脚本输入。
if [ "$ONCE" = "1" ]; then frame; else while true; do frame; sleep "$INTERVAL"; done; fi </dev/null
'@
$remote = $remote.Replace('__ONCE__', $frames).Replace('__INTERVAL__', $Interval).Replace('__HISTORY__', $History).Replace('__MY__', $myUsers)

function Convert-GpuCount([string]$s) {
    if ($s -match 'gpu(?::[\w.-]+)?[:=](\d+)') { return [int]$Matches[1] }
    return 0
}

function Convert-SlurmSeconds([string]$duration) {
    # %M 在不足一小时的时候只返回 MM:SS。未知时限不参与估算。
    if ($duration -match '^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$') {
        return [long]$Matches[1]*86400 + [long]$Matches[2]*3600 + [long]$Matches[3]*60 + [long]$Matches[4]
    }
}

function Format-Duration([double]$seconds) {
    $span = [TimeSpan]::FromSeconds([math]::Max(0.0, $seconds))
    if ($span.Days) { return '{0}d{1:00}h' -f $span.Days, $span.Hours }
    if ($span.Hours) { return '{0}h{1:00}m' -f $span.Hours, $span.Minutes }
    if ($span.Minutes) { return '{0}m{1:00}s' -f $span.Minutes, $span.Seconds }
    return "$($span.Seconds)s"
}

function Get-DispWidth([string]$s) {
    # 汉字、全角标点占两格，进度条和框线只占一格。
    return $s.Length + [regex]::Matches($s, '[\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe10-\ufe6f\uff01-\uff60\uffe0-\uffe6]').Count
}

function Get-FittedLabel([string]$s, [int]$max) {
    if ($max -le 0) { return '' }
    if ((Get-DispWidth $s) -le $max) { return $s }
    if ($max -ge 15 -and $s -match '^(.+)_20\d\d(\d{4})_(\d{4})\d\d$') {
        # 窄屏区分同名重跑，优先保留月日和时分。
        $suffix = " $($Matches[2])-$($Matches[3])"
        $label = $Matches[1] -replace '^(formal_|e6_2_)',''
        return (Get-FittedLabel $label ($max - $suffix.Length)) + $suffix
    }
    $n = [math]::Min($s.Length, $max - 1)
    while ($n -gt 0 -and (Get-DispWidth $s.Substring(0, $n)) -ge $max) { $n-- }
    return $s.Substring(0, $n).TrimEnd() + '…'
}

function Format-Cell([string]$s, [int]$size) {
    $label = Get-FittedLabel $s $size
    return $label + (' ' * ($size - (Get-DispWidth $label)))
}

# 先组装整帧，再清屏。翻页复用同一帧，不重新查询或计算 ETA。
function Add-Line([string]$Text, [string]$Color = '') {
    $text = $text -replace '[\x00-\x1f\x7f]', ' '
    $screen.Add([pscustomobject]@{ Text = Get-FittedLabel $text.TrimEnd() $viewWidth; Color = $Color })
}

function Add-Heading([string]$title, [string]$color = 'Cyan') {
    Add-Line ''
    $line = "  $title  "
    Add-Line ($line + ('─' * [math]::Max(0, $viewWidth - (Get-DispWidth $line)))) $color
}

function Add-Table($items, [string[]]$columns) {
    # 先压缩长列，避免某个很长的用户名或作业名挤掉节点和排队原因。
    $sizes = @{}
    $used = 0
    foreach ($c in $columns) {
        $sizes[$c] = Get-DispWidth $c
        foreach ($item in $items) {
            $sizes[$c] = [math]::Max($sizes[$c], (Get-DispWidth $item.$c))
        }
        $sizes[$c] = [math]::Min($viewWidth, $sizes[$c])
        $used += 2 + $sizes[$c]
    }
    while ($used -gt $viewWidth) {
        $largest = $columns | Where-Object { $_ -notin '作业号','训练进度' -and $sizes[$_] -gt [math]::Max(8, (Get-DispWidth $_)) } |
            Sort-Object { $sizes[$_] } -Descending | Select-Object -First 1
        if (-not $largest) { break }
        $sizes[$largest]--
        $used--
    }
    $header = foreach ($c in $columns) { Format-Cell $c $sizes[$c] }
    Add-Line ('  ' + ($header -join '  ')) DarkGray
    foreach ($item in $items) {
        $cells = foreach ($c in $columns) { Format-Cell $item.$c $sizes[$c] }
        Add-Line ('  ' + ($cells -join '  ')) $item.Color
    }
}

function Format-Progress([long]$step, [long]$total, [int]$size, [switch]$BarOnly) {
    if ($total -le 0) { return "$step 步  总步数未知" }
    $fraction = [math]::Min(1.0, $step / $total)
    $units = [int][math]::Floor($fraction * $size * 8)
    $bar = '█' * [math]::Floor($units / 8)
    if ($units % 8) { $bar += ' ▏▎▍▌▋▊▉'[$units % 8] }
    # 只在达到目标步数时显示 100%。
    $pct = if ($fraction -gt 0 -and $fraction -lt 0.01) { '<1' } else { [math]::Floor($fraction * 100) }
    $meter = '{0,3}% {1}' -f $pct, ($bar + ('░' * ($size - $bar.Length)))
    if ($BarOnly) { return $meter }
    return "$meter  $step/$total"
}

function Get-Training($t) {
    $age = [math]::Max(0L, [long]($t[4] -replace 's$', ''))
    $elapsed = [long]$t[8] - $age - [long]$t[6]
    $duration = if ([long]$t[6] -gt 0 -and $elapsed -gt 0) { Format-Duration $elapsed } else { '-' }
    [pscustomobject]@{
        Id = $t[9]; LogId = $t[10]; Name = $t[0]; Step = $t[1]; Total = [long]$t[7]; Age = $age
        Finished = $t[5] -eq 'finished=1'; Updated = (Format-Duration $age) + '前'
        Count = $t[2]; Latest = $t[3]; Duration = $duration
    }
}

function Get-MonitorJob($j, $training) {
    $mine = $myUsers.Split(',') -contains $j[1]
    $active = $j[3] -eq 'RUNNING'
    $elapsed = Convert-SlurmSeconds $j[4]
    $limit = Convert-SlurmSeconds $j[5]
    $remain = if ($limit -gt $elapsed) { $limit - $elapsed }
    $train = if ($mine -and $active) { $training[$j[0]] }
    # 活动作业按 Slurm 已运行时间计算，避免把目录创建后等卡的时间也算入步速。
    $eta = $null; $perStep = $null
    if ($train -and $train.Age -lt 600 -and [long]$train.Step -gt 50 -and
        $train.Total -gt [long]$train.Step -and $elapsed -gt $train.Age) {
        $perStep = ($elapsed - $train.Age) / [double]$train.Step
        $eta = ($train.Total - [long]$train.Step) * $perStep - $train.Age
        if ($eta -le 0) { $eta = $null }
    }
    [pscustomobject]@{
        Mine = $mine; Active = $active; Train = $train; ETA = $eta; PerStep = $perStep; Seconds = $remain
        ElapsedSeconds = $elapsed; LimitSeconds = $limit
        作业号 = $j[0]; 用户 = $j[1]; 名称 = $j[2]; 已运行 = $j[4]; 时限 = $j[5]
        GPU = Convert-GpuCount $j[6]; 节点 = $j[7]; 原因 = $j[8]; 优先级 = [long]$j[9]
    }
}

function Add-MyJob($job, [int]$nameWidth) {
    $name = Format-Cell $job.名称 $nameWidth
    $prefix = '  #{0}  {1}  {2} GPU' -f $job.作业号.PadRight($idWidth), $name, $job.GPU
    if ($job.Active) {
        $info = "$($job.节点)  已跑 $($job.已运行)"
        $color = 'Green'
    } else {
        $info = switch ($job.原因) {
            'Resources'  { '等待资源 (Resources)' }
            'Priority'   { '等待优先级 (Priority)' }
            'Dependency' { '等待前置作业 (Dependency)' }
            default      { $job.原因 }
        }
        $color = 'Yellow'
    }
    $line = "$prefix  $info"
    $limit = "  时限 $($job.时限)"
    if ((Get-DispWidth ($line + $limit)) -le $viewWidth) { $line += $limit }
    if ((Get-DispWidth $line) -le $viewWidth) { Add-Line $line $color }
    else { Add-Line $prefix $color; Add-Line "      $info$limit" }
    $t = $job.Train
    $barSize = [math]::Min(26, [math]::Max(8, $viewWidth - 66))
    if (-not $t -or $t.Step -eq '') {
        # 评测、诊断和刚启动的训练只有 Slurm 时限，不能用时限百分比冒充训练进度。
        $hint = if ($t) { '等待首条进度' } else { '' }
        if ($job.Active -and $job.LimitSeconds -gt 0 -and $null -ne $job.ElapsedSeconds) {
            $meter = Format-Progress $job.ElapsedSeconds $job.LimitSeconds $barSize -BarOnly
            Add-Line "      时限已用 $meter  $hint" DarkGray
        } elseif ($t) { Add-Line "      $hint" DarkGray }
        if ($t -and $t.Age -ge 600) { Add-Line "      ! 日志已有 $(Format-Duration $t.Age) 未更新" Yellow }
        return
    }

    $logAge = "日志 $($t.Updated)"
    $progress = Format-Progress $t.Step $t.Total $barSize
    $detail = "      $progress  "
    if ($viewWidth -lt 64) { Add-Line $detail Cyan; $detail = '      ' }
    if ($t.Age -ge 600) {
        Add-Line "$detail! 日志已有 $(Format-Duration $t.Age) 未更新" Yellow
    } else {
        $warning = $job.ETA -and $job.Seconds -and $job.ETA -gt $job.Seconds
        if ($warning) {
            $detail += "还需约 $(Format-Duration $job.ETA)，预计超时  "
        } elseif ($job.ETA) {
            $detail += "还需约 $(Format-Duration $job.ETA)  "
            $end = '预计 {0:MM-dd HH:mm}  ' -f (Get-Date).AddSeconds($job.ETA)
            $rate = '{0:0.00} s/步  ' -f $job.PerStep
            if ((Get-DispWidth ($detail + $rate + $end + $logAge)) -le $viewWidth) { $detail += $rate }
            if ((Get-DispWidth ($detail + $end + $logAge)) -le $viewWidth) { $detail += $end }
        } elseif ($t.Total -gt 0 -and [long]$t.Step -ge $t.Total) {
            $detail += '已达目标步数  '
        }
        if ($warning) { Add-Line ($detail + $logAge) Yellow } else { Add-Line ($detail + $logAge) Cyan }
    }
    if ($Full) {
        $weights = if ($t.Count -gt 0) { "权重 $($t.Count) 档  $($t.Latest)" } else { '暂无权重' }
        Add-Line "      $($t.Name)  $weights" DarkGray
    }
}

function Add-QueueEstimate($running) {
    # 只估算可见作业释放 8 卡的时间。是否调度还取决于优先级和依赖。
    $estimates = foreach ($job in $running) {
        if ($job.GPU -ne 8) { continue }
        if ($job.ETA -and (-not $job.Seconds -or $job.ETA -lt $job.Seconds)) {
            [pscustomobject]@{ Job = $job.作业号; Seconds = $job.ETA; Basis = '步速' }
        } elseif ($job.Seconds) {
            [pscustomobject]@{ Job = $job.作业号; Seconds = $job.Seconds; Basis = '时限' }
        }
    }
    $e = $estimates | Sort-Object Seconds | Select-Object -First 1
    if ($e) { Add-Line "  #$($e.Job) 约 $(Format-Duration $e.Seconds) 后释放 8 卡（按$($e.Basis)估算）" DarkGray }
}

function Add-TrainingHistory($archive, $accounting) {
    $sorted = @($archive | Sort-Object Age)
    Add-Heading "训练历史  $($sorted.Count)   ·   按日志更新时间排序"
    $barSize = [math]::Min(24, [math]::Max(6, $viewWidth - 69))
    $records = foreach ($t in $sorted) {
        $entry = if ($t.LogId) { $accounting[$t.LogId] }
        $status = if ($entry) { $entry.状态 } elseif ($t.Finished) { 'COMPLETED' } else { '' }
        $color = 'Yellow'
        $result = switch -Regex ($status) {
            '^COMPLETED'     { $color = 'Green'; '已完成' }
            '^CANCELLED'     { '已取消' }
            '^TIMEOUT'       { $color = 'Red'; '超时' }
            '^OUT_OF_MEMORY' { $color = 'Red'; '内存不足' }
            'FAIL'           { $color = 'Red'; '失败' }
            '^$'             { '未确认' }
            default          { $status }
        }
        $seconds = if ($entry) { Convert-SlurmSeconds $entry.耗时 }
        [pscustomobject]@{
            训练目录 = $t.Name; 结果 = $result; Color = $color
            训练进度 = Format-Progress $t.Step $t.Total $barSize
            历时 = if ($null -ne $seconds) { Format-Duration $seconds } else { $t.Duration }
            作业号 = if ($t.LogId) { $t.LogId } else { '-' }
            日志更新 = $t.Updated; 权重 = $t.Count; 最新权重 = $t.Latest
        }
    }
    if ($Full) {
        foreach ($r in $records) {
            $id = if ($r.作业号 -ne '-') { "  #$($r.作业号)" }
            Add-Line "  $($r.训练目录)  $($r.结果)$id"
            Add-Line "    $($r.训练进度)  历时 $($r.历时)" $r.Color
            Add-Line "    $($r.最新权重)  共 $($r.权重) 档  日志 $($r.日志更新)" DarkGray
        }
        return
    }
    $columns = @('训练目录','结果','训练进度')
    if ($viewWidth -ge 68) { $columns += '历时' }
    if ($viewWidth -ge 94) { $columns += '作业号' }
    if ($viewWidth -ge 108) { $columns += '日志更新' }
    Add-Table $records $columns
}

function Write-MonitorView($view) {
    $rows = $view.Rows
    if ($view.Height -gt 2) {
        if ($rows.Count -ge $view.Height) {
            # 每页固定个人作业。窗口极小时允许个人作业随正文翻页，确保没有行被丢弃。
            $fixed = [math]::Min($view.Fixed, [math]::Max(0, $view.Height - 6))
            $size = $view.Height - $fixed - 2
            # 分区前的空行作为分页边界，整张表能放下时不将表头和数据分开。
            $pages = New-Object 'System.Collections.Generic.List[object]'
            $body = New-Object 'System.Collections.Generic.List[object]'
            $section = $null
            for ($i = $fixed; $i -lt $rows.Count; $i++) {
                if (-not $rows[$i].Text) {
                    $section = $i
                    $end = $i + 1
                    while ($end -lt $rows.Count -and $rows[$end].Text) { $end++ }
                    if ($body.Count -and $body.Count + $end - $i -gt $size) {
                        $pages.Add($body)
                        $body = New-Object 'System.Collections.Generic.List[object]'
                    }
                }
                if ($body.Count -eq $size) {
                    $pages.Add($body)
                    $body = New-Object 'System.Collections.Generic.List[object]'
                    if ($null -ne $section -and $size -ge 5) { $body.AddRange($rows.GetRange($section, 2)) }
                }
                $body.Add($rows[$i])
            }
            $pages.Add($body)
            $script:page = [math]::Min($script:page, $pages.Count - 1)
            $visible = $rows.GetRange(0, $fixed)
            $visible.AddRange($pages[$script:page])
            $hint = "  $($script:page + 1)/$($pages.Count)   ← → 翻页   Home 首页   Ctrl+C 退出"
            $visible.Add([pscustomobject]@{ Text = Get-FittedLabel $hint $view.Width; Color = 'Cyan' })
            $rows = $visible
        } else { $script:page = 0 }
        try { Clear-Host } catch [System.Management.Automation.Host.HostException] { }
    }

    $useColor = -not [Console]::IsOutputRedirected
    foreach ($row in $rows) {
        # 只给历史进度条着色，避免已完成的大块绿色文字盖过当前任务。
        if ($useColor -and $row.Color -and $row.Text -match '^(.*?)(<?\d+% [█▏▎▍▌▋▊▉░]+)(.*)$') {
            Write-Host $Matches[1] -NoNewline
            Write-Host $Matches[2] -ForegroundColor $row.Color -NoNewline
            Write-Host $Matches[3]
        } elseif ($row.Color) { Write-Host $row.Text -ForegroundColor $row.Color }
        else { Write-Host $row.Text }
    }
}

function Show-Frame([string[]]$lines) {
    $section = ''; $stamp = ''; $queueError = $false
    $rows = @{ SUMMARY = @(); NODES = @(); JOBS = @(); HIST = @(); TRAIN = @(); LAUNCH = @() }
    foreach ($line in $lines) {
        if ($line -match '^##(\w+)\|?(.*)$') {
            $section = $Matches[1]
            if ($section -eq 'SUMMARY') { $stamp = $Matches[2] }
            if ($section -eq 'QUEUE_ERROR') { $queueError = $true }
        } elseif ($line -and $rows.ContainsKey($section)) {
            $rows[$section] += ,($line -split '\|')
        }
    }

    $training = @{}
    $archive = foreach ($row in $rows.TRAIN) {
        $t = Get-Training $row
        if ($t.Id) { $training[$t.Id] = $t } else { $t }
    }
    $jobs = foreach ($j in $rows.JOBS) {
        if ($j.Count -ge 9 -and $j[3] -in 'RUNNING','PENDING') { Get-MonitorJob $j $training }
    }
    $running = @($jobs | Where-Object Active | Sort-Object 作业号)
    $pending = @($jobs | Where-Object { -not $_.Active } | Sort-Object 优先级 -Descending)
    $myRun = @($running | Where-Object Mine)
    $myPend = @($pending | Where-Object Mine)
    $otherRun = @($running | Where-Object { -not $_.Mine })
    $otherPend = @($pending | Where-Object { -not $_.Mine })

    $gpuUsed = 0; $freeFull = 0; $unknown = $false
    $nodes = @(foreach ($n in $rows.NODES) {
        $cpu = $n[2] -split '/'
        $state = $n[1] -replace '-$', ''
        $available = $state -in 'idle','mixed'
        if ($n[5] -match '^\d+$') { $gpuUsed += [int]$n[5] } else { $unknown = $true }
        $free = $available -and $n[5] -eq '0'
        if ($free) { $freeFull++ }
        [pscustomobject]@{
            节点 = $n[0]; 状态 = $state; GPU = "$($n[5])/8"; CPU = "$($cpu[0])/$($cpu[3])"
            已分配G = if ($n[6] -match '^\d+$') { [int]([double]$n[6] / 1024) } else { '?' }
            空闲G = if ($n[4] -match '^\d+$') { [int]([double]$n[4] / 1024) } else { '?' }
            总内存G = [int]([double]$n[3] / 1024)
            Color = if ($free) { 'Green' } elseif (-not $available -and $state -ne 'allocated') { 'Yellow' }
        }
    })
    $gpuText = if ($unknown -or -not $nodes.Count) { '?' } else { "$gpuUsed/$($nodes.Count * 8)" }
    $freeText = if ($unknown -or -not $nodes.Count) { '?' } else { $freeFull }

    $screen = New-Object 'System.Collections.Generic.List[object]'
    $interactive = $Watch -and -not [Console]::IsOutputRedirected -and -not [Console]::IsInputRedirected
    $window = $Host.UI.RawUI.WindowSize
    $viewWidth = if ($window.Width -gt 1) { [math]::Min(120, $window.Width - 1) } else { 100 }
    $mode = if ($Watch) { "$($Interval)s 刷新   Ctrl+C 退出" } else { $sshTarget }
    $time = if ($viewWidth -lt 60) { Get-Date -Format 'HH:mm:ss' } else { Get-Date -Format 'MM-dd HH:mm:ss' }
    Add-Line "  迪拜 H100   $time 本机   $mode" Cyan
    $mine = if ($queueError) { '队列未知' } else { "运行 $($myRun.Count)   排队 $($myPend.Count)" }
    $capacity = "GPU 已分配 $gpuText   空闲整机 $freeText 台"
    $summary = "  我的作业  $mine"
    if ((Get-DispWidth "$summary     $capacity") -le $viewWidth) { Add-Line "$summary     $capacity" }
    else { Add-Line $summary; Add-Line "  $capacity" }
    if ($queueError) { Add-Line '  ! squeue 查询失败，当前作业状态未知。' Yellow }
    elseif (-not $running.Count -and $gpuUsed -gt 0) {
        Add-Line '  ! 节点已有 GPU 分配，squeue 未返回可见的运行作业。' Yellow
    }

    $nameWidth = 12; $idWidth = 9
    foreach ($job in ($myRun + $myPend)) {
        $idWidth = [math]::Max($idWidth, $job.作业号.Length)
        $nameWidth = [math]::Max($nameWidth, (Get-DispWidth $job.名称))
    }
    $nameWidth = [math]::Min($nameWidth, [math]::Max(18, $viewWidth - 46 - $idWidth))
    if ($myRun.Count) {
        Add-Heading "我的作业 · 运行中  $($myRun.Count)" Green
        foreach ($job in $myRun) { Add-MyJob $job $nameWidth }
    }
    if ($myPend.Count) {
        Add-Heading "我的作业 · 排队中  $($myPend.Count)" Yellow
        foreach ($job in $myPend) { Add-MyJob $job $nameWidth }
        if ($freeText -eq '0' -and $myPend.GPU -contains 8) { Add-QueueEstimate $running }
    }
    $fixed = $screen.Count
    $accounting = @{}
    if ($History -gt 0) {
        foreach ($h in $rows.HIST) {
            if ($h[2] -in 'RUNNING','PENDING') { continue }
            $accounting[$h[0]] = [pscustomobject]@{
                作业号 = $h[0]; 名称 = $h[1]; 状态 = $h[2] -replace ' by .+$',''
                耗时 = $h[3]; 结束时间 = $h[4] -replace 'T',' '
                Color = if ($h[2] -match 'FAIL|TIMEOUT|OUT_OF_MEMORY') { 'Red' }
                        elseif ($h[2] -match 'CANCELLED') { 'Yellow' }
            }
        }
    }
    if ($archive) { Add-TrainingHistory $archive $accounting }
    if ($accounting.Count) {
        Add-Heading "历史作业 · 最近 $History 小时  $($accounting.Count) 项"
        Add-Table ($accounting.Values | Sort-Object 结束时间 -Descending) @('作业号','名称','状态','耗时','结束时间')
    } elseif ($History -gt 0 -and $Full) { Add-Line "  最近 $History 小时 sacct 未返回已结束的作业。" DarkGray }

    if ($otherRun.Count) {
        Add-Heading "其他用户 · 运行中  $($otherRun.Count)"
        $cols = @('作业号','名称','GPU','节点','已运行')
        if ($viewWidth -ge 65 -or $Full) { $cols += '时限','用户' }
        Add-Table $otherRun $cols
    }
    if ($otherPend.Count -and $Full) {
        Add-Heading "其他用户 · 排队中  $($otherPend.Count)"
        Add-Table $otherPend @('作业号','名称','GPU','原因','时限','用户')
    } elseif ($otherPend.Count) {
        Add-Line "  另有 $($otherPend.Count) 个其他排队作业，-Full 查看明细。" DarkGray
    }

    if ($nodes.Count) {
        $part = if ($rows.SUMMARY.Count) { $rows.SUMMARY[0] }
        $caption = "节点  $($nodes.Count)"
        if ($part) { $caption += "   $($part[0])  $($part[1])   时限 $($part[2])" }
        Add-Heading $caption
        $cols = @('节点','状态','GPU','CPU','已分配G','空闲G')
        if ($viewWidth -ge 60 -or $Full) { $cols += '总内存G' }
        Add-Table $nodes $cols
    } else { Add-Line '  ! 未获取节点状态。' Yellow }

    $alive = '0'; $last = ''
    foreach ($entry in $rows.LAUNCH) {
        if ($entry[0] -match '^alive=(\d+)') { $alive = $Matches[1] } else { $last = $entry -join ' ' }
    }
    if ($alive -ne '0' -or $Full) { Add-Line "  A1 启动器（13 号）  进程 $alive  $last" DarkGray }
    if ($Full) { Add-Line "  采样 $stamp   $sshTarget" DarkGray }

    $height = if ($interactive) { $window.Height } else { 0 }
    $view = [pscustomobject]@{ Rows = $screen; Fixed = $fixed; Height = $height; Width = $viewWidth }
    if ($interactive) { $script:watchView = $view }
    Write-MonitorView $view
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
# 每个窗口独立从 stdin 读完脚本，不在登录节点覆盖其他监控进程正在读的文件。
$psi.FileName = 'ssh'; $psi.Arguments = "-o BatchMode=yes -o ConnectTimeout=25 $sshTarget bash -s"
$psi.RedirectStandardInput = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.UseShellExecute = $false
$psi.StandardOutputEncoding = [Text.Encoding]::UTF8
$p = [System.Diagnostics.Process]::Start($psi)
$errTask = $p.StandardError.ReadToEndAsync()
$gotFrame = $false
$buf = New-Object System.Collections.Generic.List[string]
try {
    # ssh 若在握手阶段就被拒（跳板机来源惩罚 / MTU 丢包 / 断网），进程会在毫秒级退出，
    # 此时写 stdin 会抛 IOException「管道已结束」；这里吞掉，改由下面统一报 ssh 的真实错误。
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($remote.Replace("`r", '') + "`n")
        $p.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        $p.StandardInput.Close()
    } catch [System.IO.IOException] { }
    # 以「读到输出结束」为准，而不是以进程退出为准：单帧模式脚本 1～2 秒就跑完，进程退出时缓冲区里可能还有没读的行
    while ($true) {
        if ($script:watchView) {
            # 等待下一帧期间在本地翻页，不另开 SSH 连接或重新发起查询。
            $read = $p.StandardOutput.ReadLineAsync()
            :poll while (-not $read.Wait(100)) {
                if (-not [Console]::KeyAvailable) { continue }
                switch ([Console]::ReadKey($true).Key) {
                    { $_ -in 'RightArrow','PageDown' } { $script:page++ }
                    { $_ -in 'LeftArrow','PageUp' }    { $script:page = [math]::Max(0, $script:page - 1) }
                    'Home' { $script:page = 0 }
                    default { continue poll }
                }
                Write-MonitorView $script:watchView
            }
            $l = $read.Result
        } else { $l = $p.StandardOutput.ReadLine() }
        if ($null -eq $l) { break }
        if ($l -eq '##END') { $gotFrame = $true; Show-Frame $buf.ToArray(); $buf.Clear(); if (-not $Watch) { break } }
        else { $buf.Add($l) }
    }
} finally {
    try { if (-not $p.HasExited) { [void]$p.WaitForExit(3000) } } catch {}
    try { if (-not $p.HasExited) { $p.Kill() } } catch {}
}
$err = ''
try { $err = [string]$errTask.Result } catch {}
$errLines = @($err -split "`r?`n" | Where-Object { $_ -and $_ -notmatch 'Permanently added|post-quantum key exchange|store now, decrypt later|may need to be upgraded' })
if ($errLines.Count -gt 0) { Write-Host "ssh: $($errLines -join ' / ')" -ForegroundColor Red }
if (-not $gotFrame) {
    $code = if ($p.HasExited) { $p.ExitCode } else { '未知' }
    Write-Host ("❌ 连不上 {0}（ssh 退出码 {1}），一帧数据都没收到。" -f $sshTarget, $code) -ForegroundColor Red
    Write-Host "   常见原因：跳板机 sshd 有来源惩罚，握手失败几次后会把本机出口 IP 临时拒绝约 10 分钟（报 Not allowed at this time / Connection closed）。" -ForegroundColor DarkYellow
    Write-Host "   先等几分钟再试，期间别连续重试；若 ping 通但握手超时，按 dubai_h100/README.md §5 检查本机 MTU 是否为 1400。" -ForegroundColor DarkYellow
    exit 1
}
