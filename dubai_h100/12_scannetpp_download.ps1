<#
.SYNOPSIS
12 号：ScanNet++ 下载薄壳（审核已过，2026-12-24）。在 Windows PowerShell 里跑（WSL 的 ssh 当前不通）。

.DESCRIPTION
官方脚本在 TUM，本脚本只做三件事：
  Upload  把本机官方脚本（download_scannetpp.py / scene_release.py / yml）scp 到服务器，并在服务器上生成填好
          token 的 yml。token 只从环境变量 SCANNETPP_TOKEN 读，经 ssh 标准输入写入服务器文件（权限 600），
          不出现在命令行、日志或仓库里。
  Run     在服务器登录节点后台启动下载（nohup + ionice -c3 让位给训练 IO）。官方脚本会把 token 打印到
          stdout（"Using token from config file: …"），日志经一个过滤器把 token 替换成 <TOKEN>。
  Status  看进度：进程数、目录体量、日志尾部、token 过滤命中数。

只下 E6 需要的：nvs_dslr（DSLR resized 图 + COLMAP 位姿 + 列表）+ iphone（视频 / 深度 / 位姿内参）；
划分 nvs_sem_train / nvs_sem_val / nvs_test。不下 mesh、语义、全景、DSLR 原图。体量【待实测】。
官方脚本对已存在文件会跳过，中断后重新 Run 即续传。

.EXAMPLE
$env:SCANNETPP_TOKEN = "<token>"; .\12_scannetpp_download.ps1 Upload
.\12_scannetpp_download.ps1 Run
.\12_scannetpp_download.ps1 Status
#>
param(
    [Parameter(Mandatory)][ValidateSet("Upload", "Run", "Status")][string]$Mode,
    [string]$LocalTools = "D:\dataset\模型数据\ScanNet++下载脚本",
    [string]$DataSsd = "/data/hq-gsced-sc/hq_gsced_sc_qm54ret4",
    [string]$DataSata = "/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4",
    [string]$Host_ = "hq_h100"
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$Ssh = "C:\Windows\System32\OpenSSH\ssh.exe"
$Scp = "C:\Windows\System32\OpenSSH\scp.exe"
$ScRoot = "$DataSata/datasets/scannetpp_raw"
$ScTools = "$ScRoot/_tools"
$ScLogD = "$DataSata/datasets/scannetpp_logs"
$ScPy = "$DataSsd/envs/msenv/bin/python"      # 下载环境（modelscope 用的 env），与训练环境隔离

function Log($m) { Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }
function RemoteBash([string]$script) {
    # 脚本经 stdin 交给远端 bash，避免引号层级问题；先去掉 CR（Windows 换行会让 bash 报 unexpected EOF）
    $script = ($script -replace "`r`n", "`n") + "`ntrue"   # 末行 [ -n ... ] && 为假时不要让整段以 1 退出
    $out = $script | & $Ssh -o ConnectTimeout=30 $Host_ "tr -d '\r' | bash -s" 2>&1
    if ($LASTEXITCODE -ne 0) { throw "远端失败（exit $LASTEXITCODE）：`n$out" }
    return ($out | Out-String).Trim()
}

switch ($Mode) {
    "Upload" {
        $tok = $env:SCANNETPP_TOKEN
        if (-not $tok) { throw "请先设置环境变量 SCANNETPP_TOKEN（不要写进任何文件）" }
        foreach ($f in "download_scannetpp.py", "scene_release.py", "download_scannetpp.yml") {
            if (-not (Test-Path -LiteralPath (Join-Path $LocalTools $f))) { throw "缺 $LocalTools\$f" }
        }
        RemoteBash "mkdir -p '$ScTools' '$ScLogD' && echo mkdir-ok" | Out-Null
        & $Scp (Join-Path $LocalTools "download_scannetpp.py") (Join-Path $LocalTools "scene_release.py") `
            (Join-Path $LocalTools "download_scannetpp.yml") "${Host_}:$ScTools/"
        if ($LASTEXITCODE -ne 0) { throw "scp 失败" }
        # 以官方 yml 为底，只覆盖 4 项（官方脚本还需要 meta_files / exclude_assets / zipped_assets 等字段）。
        # token 经 stdin 交给远端 python，由它写 local.yml（600），token 不进命令行。
        $py = @"
import os, sys, yaml
tok = sys.stdin.readline().strip()
d = yaml.safe_load(open('$ScTools/download_scannetpp.yml'))
d['token'] = tok
d['data_root'] = '$ScRoot'
d['download_splits'] = ['nvs_sem_train', 'nvs_sem_val', 'nvs_test']
d['download_options'] = ['nvs_dslr', 'iphone']   # 资源组（option_assets 的键）；download_assets 是逐项资产名，不能填组名
d.pop('download_assets', None)
d.pop('download_scenes', None)
p = '$ScTools/download_scannetpp.local.yml'
with open(p, 'w') as f:
    yaml.safe_dump(d, f, sort_keys=False)
os.chmod(p, 0o600)
assert os.path.getsize(p) > 1000, 'yml 写入为空'
print('yml-ok')
"@
        $py | & $Ssh -o ConnectTimeout=30 $Host_ "cat > '$ScTools/_gen_yml.py' && echo gen-ok"
        if ($LASTEXITCODE -ne 0) { throw "写生成脚本失败" }
        $tok | & $Ssh -o ConnectTimeout=30 $Host_ "'$ScPy' '$ScTools/_gen_yml.py' && rm -f '$ScTools/_gen_yml.py' && chmod 600 '$ScTools/download_scannetpp.local.yml'"
        if ($LASTEXITCODE -ne 0) { throw "生成服务器 yml 失败" }        # token 只经 stdin 写入远端文件；远端 umask 077 + chmod 600
        $yml | & $Ssh -o ConnectTimeout=30 $Host_ "umask 077 && cat > '$ScTools/download_scannetpp.local.yml' && chmod 600 '$ScTools/download_scannetpp.local.yml' && echo yml-ok"
        if ($LASTEXITCODE -ne 0) { throw "写服务器 yml 失败" }
        RemoteBash "echo `"  yml token 行数: `$(grep -c '^token: .' '$ScTools/download_scannetpp.local.yml')`"; echo '  文件:'; ls -l --time-style=+ '$ScTools' | tail -n +2 | awk '{print `"    `", `$1, `$5, `$7}'"
        Log "✅ 上传完成。下一步：.\12_scannetpp_download.ps1 Run"
    }
    "Run" {
        RemoteBash @"
set -o pipefail
[ -f '$ScTools/download_scannetpp.py' ] || { echo "❌ 服务器缺官方脚本，先跑 Upload"; exit 2; }
[ -f '$ScTools/download_scannetpp.local.yml' ] || { echo "❌ 服务器缺 yml，先跑 Upload"; exit 2; }
[ -x '$ScPy' ] || { echo "❌ 缺下载环境 python $ScPy"; exit 2; }
'$ScPy' -c "import munch, tqdm, yaml" 2>/dev/null || { echo "⚠️ msenv 缺 munch/tqdm/pyyaml，安装"; '$ScPy' -m pip install --no-deps -q munch tqdm pyyaml || exit 3; }
if pgrep -f download_scannetpp.py >/dev/null; then echo "❌ 已有 download_scannetpp.py 在运行（Status 查看）"; exit 3; fi
mkdir -p '$ScLogD' '$ScRoot'
L='$ScLogD'/scannetpp_`$(date +%Y%m%d_%H%M%S).log
# 官方脚本会把 token 打印到 stdout；过滤器从 yml 读 token 做替换，token 不进任何命令行
export SC_TOKEN_FILTER=`$(awk '/^token: /{print `$2}' '$ScTools/download_scannetpp.local.yml')
# msenv 的 OpenSSL 默认证书路径仍指向迁移前的旧账号目录（目录搬家后为空），显式用系统证书
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
echo y | nohup ionice -c3 '$ScPy' '$ScTools/download_scannetpp.py' '$ScTools/download_scannetpp.local.yml' 2>&1 \
  | '$ScPy' -c 'import sys,os
t=os.environ.get("SC_TOKEN_FILTER","")
for l in sys.stdin:
    sys.stdout.write(l.replace(t,"<TOKEN>") if t else l); sys.stdout.flush()' > "`$L" 2>&1 &
PID=`$!
unset SC_TOKEN_FILTER
echo "📦 ScanNet++ 下载已启动 pid `$PID → `$L（data_root $ScRoot）"
"@
    }
    "Status" {
        RemoteBash @"
echo "📦 进程: `$(pgrep -fc download_scannetpp.py || true)   目录: `$(du -sh '$ScRoot' 2>/dev/null | cut -f1)   场景数: `$(ls -d '$ScRoot'/data/*/ 2>/dev/null | wc -l)"
L=`$(ls -t '$ScLogD'/scannetpp_*.log 2>/dev/null | head -1)
[ -n "`$L" ] && { echo "   日志: `$L"; tail -n 5 "`$L" | cut -c1-160; echo "   token 过滤命中行数: `$(grep -c '<TOKEN>' "`$L")"; }
"@
    }
}
