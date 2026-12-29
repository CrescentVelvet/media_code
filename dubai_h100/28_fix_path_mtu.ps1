<#
.SYNOPSIS
  28 号：检查并持久化 WLAN 路径 MTU=1400（修「跳板机握手超时 → 来源惩罚」根因）。

.DESCRIPTION
  现象（2026-12-26 实测，2026-12-29 复核）：本机到跳板机 65.49.231.154 的路径 MTU 只有 1400
  （ping -f -l 1372 通、-l 1373 报"需要拆分数据包"）。MTU 仍是 1500 时，跳板机发回的
  KEXINIT 大包被丢，客户端等 LoginGraceTime 超时，跳板机 sshd 记 10 s 惩罚，累积两次就
  拒绝本机出口 IP 约 10 分钟（`Not allowed at this time` / `Connection closed`）。
  12-26 用管理员 netsh 设过 MTU=1400，但 12-29 复核发现只写进了 ActiveStore，
  PersistentStore 为空、注册表无 Mtu 值，重启/重连后仍会回退到 1500。

  本脚本：
    不带参数  —— 只读检查：路径 MTU 探测 + 当前生效 MTU + 是否已持久化；
    加 -Apply —— 需要管理员 PowerShell；执行 netsh ... store=persistent 并复核。

.EXAMPLE
  .\dubai_h100\28_fix_path_mtu.ps1
  # 管理员 PowerShell 里：
  .\dubai_h100\28_fix_path_mtu.ps1 -Apply
#>
param(
    [switch]$Apply,
    [string]$IfAlias = 'WLAN 2',
    [string]$JumpIp = '65.49.231.154'
)
$ErrorActionPreference = 'Continue'

function Test-PingSize([int]$Payload) {
    $r = & ping.exe -n 1 -f -l $Payload $JumpIp 2>&1 | Out-String
    return ($r -match 'TTL=')
}

$o = @()
$o += "== 路径 MTU 探测（$JumpIp，DF 置位）"
$probe = @(1372, 1373)
foreach ($p in $probe) {
    $o += ("  payload {0} (IP {1}): {2}" -f $p, ($p + 28), $(if (Test-PingSize $p) { '通' } else { '丢/需拆分' }))
}
if (-not (Test-PingSize 1372)) { $o += "  ⚠️ 1372 不通，可能换了网络；下面按当前值判断即可" }

$act = Get-NetIPInterface -InterfaceAlias $IfAlias -AddressFamily IPv4 -PolicyStore ActiveStore -ErrorAction SilentlyContinue
$per = Get-NetIPInterface -InterfaceAlias $IfAlias -AddressFamily IPv4 -PolicyStore PersistentStore -ErrorAction SilentlyContinue
$o += ("== {0} 当前生效 MTU: {1}" -f $IfAlias, $act.NlMtu)
$o += ("== {0} 持久化 MTU:   {1}" -f $IfAlias, $(if ($per -and $per.NlMtu) { $per.NlMtu } else { '(空，重启后会回 1500)' }))

if ($act.NlMtu -eq 1400 -and $per -and $per.NlMtu -eq 1400) {
    $o += "✅ MTU 1400 已生效且已持久化，无需处理"
    $o | Write-Output
    exit 0
}

if (-not $Apply) {
    if ($act.NlMtu -eq 1400) {
        $o += "⚠️ 当前生效 1400 但未持久化。用管理员 PowerShell 执行："
    } else {
        $o += "⚠️ 当前生效 $($act.NlMtu)，不是 1400。用管理员 PowerShell 执行："
    }
    $o += "   netsh interface ipv4 set subinterface `"$IfAlias`" mtu=1400 store=persistent"
    $o += "   或： .\\dubai_h100\\28_fix_path_mtu.ps1 -Apply"
    $o | Write-Output
    exit 1
}

$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$pr = New-Object Security.Principal.WindowsPrincipal($id)
if (-not $pr.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $o += "❌ -Apply 需要管理员权限；请用「以管理员身份运行」的 PowerShell 重跑"
    $o | Write-Output
    exit 2
}

$out = & netsh.exe interface ipv4 set subinterface $IfAlias mtu=1400 store=persistent 2>&1 | Out-String
$o += ("== netsh 输出: {0} (exit={1})" -f ($out.Trim()), $LASTEXITCODE)
$per2 = Get-NetIPInterface -InterfaceAlias $IfAlias -AddressFamily IPv4 -PolicyStore PersistentStore -ErrorAction SilentlyContinue
$act2 = Get-NetIPInterface -InterfaceAlias $IfAlias -AddressFamily IPv4 -PolicyStore ActiveStore -ErrorAction SilentlyContinue
$o += ("== 复核：Active={0}  Persistent={1}" -f $act2.NlMtu, $per2.NlMtu)
if ($per2.NlMtu -eq 1400) { $o += "✅ 已写入持久化存储" } else { $o += "❌ 仍为空，检查 netsh 输出" }
$o | Write-Output
if ($per2.NlMtu -eq 1400) { exit 0 } else { exit 3 }
