#!/usr/bin/env python3
"""不依赖 Slurm 的 SplatAnything 真实训练启动器。

仅在管理员允许直接运行训练的节点上使用。默认启动 8 卡 torchrun DDP，训练主体仍
是 10_sa_train.py；日志同时写入终端和运行目录。按 Ctrl-C 停止，不自动重启。

示例：
  python3 12a_sa_train_noslurm.py --gpus 0,1,2,3,4,5,6,7
  python3 12a_sa_train_noslurm.py --gpus 0 --iters 100
  python3 12a_sa_train_noslurm.py --scene /path/to/images --iters 250000
  python3 12a_sa_train_noslurm.py --rundir /path/to/run --resume

环境：
  缺省 source /data/00950754/envs/activate_splatanything.sh。
  其它机器用 --activate /path/to/activate.sh 覆盖，或设 SPLATANYTHING_DIR 和
  SPLATANYTHING_MODEL_DIR。原 SA_* 环境变量仍可传；显式命令行参数优先。
"""
import argparse
import base64
import os
import signal
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = SCRIPT_DIR / "10_sa_train.py"
DEFAULT_ACTIVATE = Path("/data/00950754/envs/activate_splatanything.sh")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7",
                   help="逗号分隔的物理 GPU 编号；cpu = CPU 调试（默认 0..7）")
    p.add_argument("--python", default="",
                   help="Python 解释器；缺省用 --activate 之后的 python3（PATH）")
    p.add_argument("--train-script", default=str(TRAIN_SCRIPT),
                   help="训练主体路径（默认同目录 10_sa_train.py）")
    p.add_argument("--activate", default=str(DEFAULT_ACTIVATE),
                   help="训练前 source 的环境脚本；空字符串 = 不 source")
    p.add_argument("--runs-root", default="/data/00950754/runs/sa_train",
                   help="新建运行目录的父目录")
    p.add_argument("--rundir", default=os.environ.get("SA_RUNDIR", ""),
                   help="运行目录；缺省新建 run_<时间戳>_<PID>")
    p.add_argument("--scene", default=os.environ.get("SA_SCENE", ""),
                   help="单个真实场景 images 目录")
    p.add_argument("--scenes", default=os.environ.get("SA_SCENES", ""),
                   help="逗号分隔的多个场景 images 目录")
    p.add_argument("--iters", type=int, default=int(os.environ.get("SA_ITERS", "250000")),
                   help="总训练步数；0 = 不限（默认 250000）")
    p.add_argument("--max-hours", type=float, default=0.0,
                   help="可选的主动收尾时限，0 = 不限（默认 0）")
    p.add_argument("--res", type=int, default=int(os.environ.get("SA_RES", "504")))
    p.add_argument("--n-views", type=int, default=int(os.environ.get("SA_NVIEWS", "8")))
    p.add_argument("--rotate-every", type=int,
                   default=int(os.environ.get("SA_ROTATE", "500")))
    p.add_argument("--lr", type=float, default=float(os.environ.get("SA_LR", "1e-5")))
    p.add_argument("--train-scope", choices=("all", "gshead"),
                   default=os.environ.get("SA_SCOPE", "all"))
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=int(os.environ.get("SA_SEED", "1234")))
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--ckpt-every", type=int,
                   default=int(os.environ.get("SA_CKPT_EVERY", "20000")))
    p.add_argument("--resume", action="store_true",
                   default=os.environ.get("SA_RESUME", "0") == "1",
                   help="从 --rundir/ckpt.pt 恢复；缺文件时报错")
    p.add_argument("--pose-mode", action="store_true",
                   default=os.environ.get("SA_POSE", "0") == "1")
    p.add_argument("--dry-run", action="store_true",
                   help="只检查路径、GPU 编号并打印完整命令，不启动训练")
    p.add_argument("extra", nargs=argparse.REMAINDER,
                   help="在 -- 后追加传给 10_sa_train.py 的参数")
    return p.parse_args()


def parse_gpus(text):
    if text.strip().lower() == "cpu":
        return []
    fields = [x.strip() for x in text.split(",")]
    if not fields or any(not x.isdigit() for x in fields):
        raise SystemExit("❌ --gpus 必须是逗号分隔的非负编号，或 cpu")
    ids = [int(x) for x in fields]
    if len(set(ids)) != len(ids):
        raise SystemExit("❌ --gpus 不能重复")
    return ids


def validate(args):
    if not Path(args.train_script).is_file():
        raise SystemExit("❌ 训练主体不存在：%s" % args.train_script)
    if args.python and "/" in args.python and not Path(args.python).is_file():
        raise SystemExit("❌ Python 不存在：%s" % args.python)
    if args.activate and not Path(args.activate).is_file():
        raise SystemExit("❌ 环境脚本不存在：%s（用 --activate '' 可关闭）" % args.activate)
    if args.res % 14:
        raise SystemExit("❌ --res 必须是 14 的倍数")
    if args.iters < 0 or args.max_hours < 0 or args.n_views <= 0:
        raise SystemExit("❌ iters/max-hours 不能为负，n-views 必须大于 0")
    if args.scene and args.scenes:
        raise SystemExit("❌ --scene 与 --scenes 只能给一个")
    if args.resume and not args.rundir:
        raise SystemExit("❌ --resume 必须同时指定已有 --rundir")
    if args.resume and not (Path(args.rundir) / "ckpt.pt").is_file():
        raise SystemExit("❌ 续训快照不存在：%s" % (Path(args.rundir) / "ckpt.pt"))


def build_probe(source_part, py, activate, gpu_ids):
    """构造环境预检的 bash 串（单引号包 Python 代码，避免多层转义）。

    预检放在激活之后：确认解释器能 import torch 并打印实际解析到的路径，
    否则 torchrun 会用系统解释器跑到一半才报 ModuleNotFoundError: torch。
    GPU 模式额外校验 CUDA 可用性与可见卡数：NVML/驱动失效时
    torch.cuda.is_available() 为 False，不拦住就会退化成 CPU 空跑
    （显存为空），并在几分钟后报成 gsplat JIT 的无关 IndexError。
    """
    # 内层 Python 代码只能用双引号：外层是 shell 单引号串，混用单引号会截断。
    checks = [
        "import sys, torch",
        'print("  🔧 解释器: %s" % sys.executable)',
        'print("  🔧 torch : %s" % torch.__version__)',
    ]
    if gpu_ids:
        # 诊断分支用 base64 传多行代码：exec 的字符串参数含引号，
        # 放在 shell 单引号串里会被截断（实测报 syntax error near '('）。
        diag = (
            "import os\n"
            'print("  ── 诊断 ──")\n'
            'print("  CVD           : %r" % os.environ.get("CUDA_VISIBLE_DEVICES"))\n'
            'print("  /dev/nvidia0  : %s" % os.path.exists("/dev/nvidia0"))\n'
            'print("  /dev/nvidiactl: %s" % os.path.exists("/dev/nvidiactl"))\n'
            'os.system("nvidia-smi -L 2>&1 | head -3")\n'
            "sys.exit(99)\n"
        )
        diag_b64 = base64.b64encode(diag.encode("utf-8")).decode("ascii")
        checks += [
            "n = torch.cuda.device_count()",
            'ok = torch.cuda.is_available() and n >= %d' % len(gpu_ids),
            'print("  🎮 CUDA  : avail=%s count=%d（需要 ' + str(len(gpu_ids))
            + '）" % (torch.cuda.is_available(), n))',
            # 失败时把现场环境打出来：NVML 失效与 CVD 被污染的签名不同，
            # 不打现场就只能靠猜（历史上这个错被误判成 gsplat 编译问题）。
            # 用 and 短路而非 if：'; ' 后面不能直接跟 if 复合语句（SyntaxError）。
            'ok or exec(__import__("base64").b64decode("%s").decode("utf-8"))'
            % diag_b64,
        ]
    code = "; ".join(checks)
    return ("%s"
            "{ command -v %s >/dev/null 2>&1 || { echo '❌ 找不到 %s，请检查 --activate'; exit 97; }; } && "
            "%s -c '%s' || { echo '❌ %s 预检未通过：无法 import torch，或 CUDA 不可用/卡数不足'; exit 98; }"
            % (source_part, py, py, py, code, py))


def main():
    args = parse_args()
    gpu_ids = parse_gpus(args.gpus)
    validate(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rundir = Path(args.rundir) if args.rundir else Path(args.runs_root) / (
        "run_%s_%d" % (stamp, os.getpid()))
    rundir.mkdir(parents=True, exist_ok=True)

    train_args = [
        "--res", str(args.res), "--n-views", str(args.n_views),
        "--rotate-every", str(args.rotate_every), "--iters", str(args.iters),
        "--lr", str(args.lr), "--train-scope", str(args.train_scope),
        "--grad-clip", str(args.grad_clip), "--seed", str(args.seed),
        "--rundir", str(rundir), "--ckpt-every", str(args.ckpt_every),
        "--log-every", str(args.log_every), "--max-hours", str(args.max_hours),
    ]
    if args.scene:
        train_args += ["--scene", args.scene]
    if args.scenes:
        train_args += ["--scenes", args.scenes]
    if args.pose_mode:
        train_args.append("--pose-mode")
    if args.resume:
        train_args.append("--resume")
    if args.extra:
        if args.extra[0] != "--":
            raise SystemExit("❌ 训练本体的额外参数请放在 -- 之后")
        train_args += args.extra[1:]

    # 解释器必须在 source 环境之后再解析：绝对路径会绕过 conda 的 PATH，
    # 用系统 /usr/bin/python3 时会报 ModuleNotFoundError: No module named 'torch'。
    py = args.python or "python3"
    if gpu_ids:
        cmd = [py, "-m", "torch.distributed.run", "--standalone",
               "--nnodes=1", "--nproc-per-node", str(len(gpu_ids)),
               str(args.train_script)] + train_args
    else:
        train_args.append("--device=cpu")
        cmd = [py, "-m", "torch.distributed.run", "--standalone",
               "--nnodes=1", "--nproc-per-node", "1",
               str(args.train_script)] + train_args

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu_ids) if gpu_ids else ""
    env["SA_RUNDIR"] = str(rundir)
    env["SA_SCRIPT_DIR"] = str(SCRIPT_DIR)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "8")
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.pop("SLURM_JOB_ID", None)
    env.pop("SLURM_JOB_END_TIME", None)

    log_path = rundir / "console.log"
    print("🚀 SplatAnything 无 Slurm 训练", flush=True)
    print("  主机    : %s" % socket.gethostname(), flush=True)
    print("  GPU     : %s" % (args.gpus if gpu_ids else "CPU"), flush=True)
    print("  进程数  : %d" % (len(gpu_ids) if gpu_ids else 1), flush=True)
    print("  输出    : %s" % rundir, flush=True)
    print("  日志    : %s" % log_path, flush=True)
    print("  命令    : %s" % subprocess.list2cmdline(cmd), flush=True)
    print("  停止    : Ctrl-C；不会自动重启或提交新作业", flush=True)
    if args.dry_run:
        print("✅ dry-run 检查通过，未启动训练", flush=True)
        return 0

    # bash 只负责按用户指定的方式激活环境；torchrun 的真实输出原样保留并落盘。
    quoted = " ".join("'%s'" % x.replace("'", "'\\''") for x in cmd)
    source_part = ("source '%s' && " % args.activate) if args.activate else ""
    probe = build_probe(source_part, py, args.activate, gpu_ids)
    print("  预检    : %s" % py, flush=True)
    chk = subprocess.run(["bash", "-c", probe], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    sys.stdout.write(chk.stdout)
    if chk.returncode != 0:
        print("❌ 环境预检失败（退出码 %d），未启动训练" % chk.returncode, flush=True)
        if gpu_ids:
            print("   节点 CUDA 不可用或可见卡数不足时，先跑 nvidia-smi 确认：\n"
                  "   正常会列出 8 张卡；驱动/NVML 失效时报 "
                  "'Failed to initialize NVML: Unknown Error'。\n"
                  "   这是节点侧状态问题，等恢复后重跑；CPU 调试用 --gpus cpu。",
                  flush=True)
        return chk.returncode
    shell_cmd = source_part + quoted
    with open(log_path, "a", encoding="utf-8", newline="\n") as log:
        log.write("start=%s\ncommand=%s\n" % (datetime.now().isoformat(), quoted))
        log.flush()
        proc = subprocess.Popen(["bash", "-c", shell_cmd], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, start_new_session=True)
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            rc = proc.wait()
        except KeyboardInterrupt:
            print("\n⚠️ 收到 Ctrl-C，终止 torchrun 进程组", flush=True)
            # torchrun 的子进程同属新建进程组；只 terminate bash 会漏掉 worker。
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            rc = 130
        log.write("end=%s\nexit_code=%d\n" % (datetime.now().isoformat(), rc))
    if rc:
        print("❌ 训练退出码 %d；日志：%s" % (rc, log_path), flush=True)
    else:
        print("🎉 训练完成；日志：%s" % log_path, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
