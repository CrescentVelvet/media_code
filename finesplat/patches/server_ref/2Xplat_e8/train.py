import math
import os
import time
import torch
import importlib
import torch.distributed as dist
from typing import Any
from rich import print
from copy import deepcopy
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP

from src.utils.init_utils import init_config, init_distributed, init_wandb_and_backup
from src.utils.training_utils import (
    create_optimizer, create_lr_scheduler, auto_resume_job, print_rank0,
    update_ema, requires_grad,
    save_checkpoint, log_to_console, log_to_wandb,
)
from src.datasets import get_train_data_loader


AMP_DTYPE = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "tf32": torch.float32,
}


# ---------------------------------------------------------------------------
# Model initialization
# ---------------------------------------------------------------------------

def load_model(config: DictConfig, device: torch.device) -> tuple[DDP, torch.nn.Module]:
    """Instantiate model + EMA, load pretrained weights, and wrap model in DDP."""
    module_path, class_name = config.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(module_path).__dict__[class_name]

    model = ModelClass(config).to(device)
    load_msg = model.load_ckpt(config.model.mvp_weights_path)
    print(load_msg)

    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    model = DDP(model, find_unused_parameters=True, device_ids=[device.index])
    return model, ema


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

def set_epoch(data_loader: torch.utils.data.DataLoader, epoch: int) -> None:
    """Propagate epoch to sampler, batch_sampler, and dataset for reproducible shuffling."""
    if hasattr(data_loader, "dataset") and hasattr(data_loader.dataset, "set_epoch"):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, "sampler") and hasattr(data_loader.sampler, "set_epoch"):
        data_loader.sampler.set_epoch(epoch)
    if hasattr(data_loader, "batch_sampler") and hasattr(data_loader.batch_sampler, "set_epoch"):
        data_loader.batch_sampler.set_epoch(epoch)


def build_input_target_dicts(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Move batch tensors to device and split into input-view and target-view dicts."""
    tensors = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    input_dict = {
        "image": tensors["input_image"],
        "fxfycxcy": tensors["input_fxfycxcy"],
        "c2w": tensors["input_c2w"],
        "image_indices": tensors["input_indices"],
    }
    target_dict = {
        "image": tensors["target_image"],
        "fxfycxcy": tensors["target_fxfycxcy"],
        "c2w": tensors["target_c2w"],
        "image_indices": tensors["target_indices"],
    }
    # [exp448-depth] E6 深度监督三键透传（无深度数据集不含这些键 → 行为与原版逐位相同）
    for _k in ("input_depth", "input_depth_valid", "input_depth_scale_f"):
        if _k in tensors:
            input_dict[_k[len("input_"):]] = tensors[_k]
    return input_dict, target_dict


# ---------------------------------------------------------------------------
# Training step utilities
# ---------------------------------------------------------------------------

def forward_step(
    model: DDP,
    input_dict: dict[str, torch.Tensor],
    target_dict: dict[str, torch.Tensor],
    amp_context: torch.autocast,
) -> Any:
    """Run one forward pass under the given AMP context."""
    with amp_context:
        return model(input_dict, target_dict)


def backward_step(
    model: DDP,
    loss: torch.Tensor,
    grad_accum_steps: int,
    should_sync_grads: bool,
) -> None:
    """Scale loss and backward; suppress AllReduce during accumulation steps."""
    scaled_loss = loss / grad_accum_steps
    if should_sync_grads:
        scaled_loss.backward()
    else:
        with model.no_sync():
            scaled_loss.backward()


def clip_and_step(
    optimizer: torch.optim.Optimizer,
    param_list: list[torch.nn.Parameter],
    clip_norm: float,
) -> tuple[float, bool]:
    """Clip gradients and step the optimizer.

    🔴 [exp448-nan] 2026-12-11 审查项 1：原实现只由调用方查 loss 是否有限，
    **梯度非有限时仍会进 optimizer**。实测复现：`loss=0.0` 而 `grad=inf` 时，
    `optimizer.step()` 后参数变成 NaN —— 之后所有 step 都无效且静默。

    ⚠️ **梯度裁剪不能代替数值检查**：`clip_grad_norm_` 只做缩放，
    inf/NaN 缩放后仍是 inf/NaN。

    Returns:
        (grad_norm, stepped)：stepped=False 表示梯度非有限、**未**更新 optimizer。
    """
    grad_norm = torch.nn.utils.clip_grad_norm_(param_list, max_norm=clip_norm).item()
    # 🔴 梯度范数非有限 → 绝不进 optimizer（否则参数被污染成 NaN）
    if not (math.isfinite(grad_norm) and grad_norm == grad_norm):
        return grad_norm, False
    optimizer.step()
    return grad_norm, True


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def training_loop(
    training_cfg: DictConfig,
    model: DDP,
    ema: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    ddp_info: Any,
    amp_context: torch.autocast,
    start_step: int,
    cur_step: int,
    cur_param_step: int,
    total_forward_steps: int,
    grad_accum_steps: int,
    optim_params: list[torch.nn.Parameter],
) -> None:
    """Outer epoch loop; iterates until total_forward_steps is reached."""
    for epoch in range(1_000_000):
        set_epoch(data_loader, epoch)

        for batch_data in data_loader:
            # 🔴 [exp448-nan] 官方用 `==`：恢复步数已超过目标时**永远不满足**，
            #    训练继续跑下去。改成 `>=`（审查项 6，实测：恢复 step=3、目标 step=2
            #    后仍继续更新）。
            if cur_step >= total_forward_steps:
                if cur_step > total_forward_steps:
                    print_rank0(
                        f"[exp448-nan] ⚠️ 恢复步数 cur_step={cur_step} 已超过目标 "
                        f"total_forward_steps={total_forward_steps}，立即停止"
                    )
                return

            step_start_time = time.time()
            input_dict, target_dict = build_input_target_dicts(batch_data, ddp_info.device)
            model_output = forward_step(model, input_dict, target_dict, amp_context)

            # Sync gradients only on the final accumulation step so AllReduce
            # is not triggered on every micro-step.
            is_last_accum_step = (
                (cur_step + 1) % grad_accum_steps == 0
                or cur_step + 1 == total_forward_steps
            )
            backward_step(model, model_output.loss_metrics.loss, grad_accum_steps, is_last_accum_step)
            cur_step += 1

            grad_norm = 0.0
            if is_last_accum_step:
                loss = model_output.loss_metrics.loss
                loss_is_finite = not (torch.isnan(loss) or torch.isinf(loss))
                stepped = False
                if loss_is_finite:
                    # 🔴 [exp448-nan] 梯度也必须有限（审查项 1）
                    grad_norm, stepped = clip_and_step(
                        optimizer, optim_params, training_cfg.grad_clip_norm)
                    if stepped:
                        cur_param_step += 1

                # 🔴 [exp448-nan] 跨卡汇总异常状态（审查项 2）。
                # 原实现各 rank 独立决定跳步：DDP 下 rank0 跳过、rank1 更新 →
                # 两卡参数分裂，且下次 AllReduce 把 NaN 广播给所有卡。
                # 实测（两进程 Gloo）：rank0 参数仍 1.0、rank1 变成 NaN。
                bad_local = 0 if stepped else 1
                bad_t = torch.tensor([bad_local], device=ddp_info.device, dtype=torch.int32)
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                bad_any = int(bad_t.item()) > 0

                if bad_any:
                    # ⚠️ 策略：**统一终止并诊断**（审查建议），不新增复杂跳步机制。
                    # 理由：异常后继续跑出来的 checkpoint 本来也不可信，
                    # 而「跳过」会掩盖问题并让各 rank 状态分裂。
                    optimizer.zero_grad(set_to_none=True)
                    print_rank0("")
                    print_rank0("=" * 72)
                    print_rank0(f"🔴 [exp448-nan] 训练在 forward_step={cur_step} 检测到非有限值，"
                                f"按策略**统一终止**")
                    print_rank0(f"   loss 有限: {loss_is_finite}   grad_norm: {grad_norm}")
                    print_rank0(f"   本 rank 是否异常: {bad_local}   "
                                f"全局是否有 rank 异常: {bad_any}")
                    print_rank0(f"   param_update_step={cur_param_step}（本步未计入）")
                    print_rank0("   诊断建议：")
                    print_rank0("     1) 查最近一次正常 ckpt 的 loss 曲线是否已发散")
                    print_rank0("     2) 降 lr 或关 AMP 后重试")
                    print_rank0("     3) 若 grad_norm 是 inf 而 loss 有限，多半是 AMP 溢出")
                    print_rank0("=" * 72)
                    # 🔴 异常终止时**不**推进 scheduler / EMA（审查项 3），
                    #    也**不**写 checkpoint（避免留下不可信的产物）。
                    raise RuntimeError(
                        f"[exp448-nan] non-finite loss/grad at forward_step={cur_step}, "
                        f"terminating on all ranks"
                    )

                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                update_ema(ema, model.module)

            if ddp_info.is_main_process:
                loss_dict = {k: float(f"{v.item():.6f}") for k, v in model_output.loss_metrics.items()}
                iter_time = time.time() - step_start_time
                lr = optimizer.param_groups[0]["lr"]

                log_to_console(epoch, cur_step, cur_param_step, iter_time, lr, loss_dict,
                               training_cfg.print_every, start_step)
                log_to_wandb(cur_step, cur_param_step, iter_time, lr, grad_norm, loss_dict,
                             training_cfg.wandb_log_every, start_step)

                if cur_step % training_cfg.checkpoint_every == 0 or cur_step == total_forward_steps:
                    save_checkpoint(model, ema, optimizer, lr_scheduler,
                                    cur_step, cur_param_step, training_cfg.checkpoint_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Initialize distributed training, build all components, and run the training loop."""
    config = init_config()

    os.environ["OMP_NUM_THREADS"] = str(config.training.get("num_threads", 1))

    ddp_info = init_distributed(seed=777)
    dist.barrier()

    if ddp_info.is_main_process:
        init_wandb_and_backup(config)
    dist.barrier()

    # Disable TF32 for numerical stability in distributed training
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    amp_context = torch.autocast(
        enabled=config.training.use_amp,
        device_type="cuda",
        dtype=AMP_DTYPE[config.training.amp_dtype],
    )

    data_loader = get_train_data_loader(
        config,
        num_workers=config.training.num_workers,
        shuffle=True,
        drop_last=True,
        pin_mem=True,
    )

    param_update_steps = config.training.train_steps
    grad_accum_steps = config.training.grad_accum_steps
    # [exp448-stop] train_steps 只做 cosine horizon；stop_steps 才是停机点。
    # 官方没有 stop_steps：写进 yaml 也不会生效，训练会跑满 horizon。
    _stop = config.training.get("stop_steps", None)
    if _stop is None:
        _stop = param_update_steps
    _stop = int(_stop)
    if _stop > param_update_steps:
        raise RuntimeError(
            f"[exp448-stop] stop_steps={_stop} > train_steps={param_update_steps}："
            "停机点不能超过 cosine horizon"
        )
    if _stop != param_update_steps:
        print_rank0(
            f"[exp448-stop] cosine horizon={param_update_steps}，停机点 stop_steps={_stop}"
        )
    total_forward_steps = _stop * grad_accum_steps

    model, ema = load_model(config, ddp_info.device)

    optimizer, optimized_param_dict, _ = create_optimizer(
        model,
        config.training.weight_decay,
        config.training.lr,
        (config.training.beta1, config.training.beta2),
    )
    optim_params = list(optimized_param_dict.values())

    scheduler_type = config.training.get("scheduler_type", "cosine")
    lr_scheduler = create_lr_scheduler(
        optimizer, param_update_steps, config.training.warmup, scheduler_type=scheduler_type
    )

    ckpt_load_path = config.training.get("resume_ckpt", "") or config.training.checkpoint_dir
    reset_training_state = config.training.get("reset_training_state", False)
    optimizer, lr_scheduler, cur_step, cur_param_step, _ema_restored = auto_resume_job(
        ckpt_load_path, model, optimizer, lr_scheduler, reset_training_state,
        ema=ema,  # [stage1c] resume 时恢复 ckpt 内 EMA，不用当前 model 重建
    )
    dist.barrier()

    # 🔴 [exp448-nan] 启动时核对恢复步数与目标（审查项 6）。
    #    缩短 stop_steps 后若用旧 ckpt 恢复，必须显式报出来而非静默继续/静默不训。
    if cur_step > total_forward_steps:
        print_rank0("")
        print_rank0("=" * 72)
        print_rank0(f"🔴 [exp448-nan] 恢复步数 cur_step={cur_step} > 目标 "
                    f"total_forward_steps={total_forward_steps}")
        print_rank0("   → 训练不会进行任何更新即退出。")
        print_rank0("   → 若要继续训，调大 stop_steps；若想从更早的 ckpt 恢复，")
        print_rank0("     把 resume_ckpt 指向那个 ckpt。")
        print_rank0("=" * 72)
        raise RuntimeError(
            f"[exp448-nan] resume step {cur_step} > target {total_forward_steps}"
        )
    if cur_step == total_forward_steps:
        print_rank0(f"[exp448-nan] cur_step={cur_step} 已等于目标，训练立即结束")

    start_step = cur_step
    # [stage1c-ema] 原实现无条件 `update_ema(ema, model.module, decay=0)`，
    # 而 update_ema 公式是 `ema.mul_(decay).add_(model, alpha=1-decay)`，
    # decay=0 → ema = model，**把 auto_resume_job 刚恢复的 EMA 全部覆盖**，
    # 断点恢复与连续训练不一致（2026-12-11 审查指出，已用源码核实）。
    if not _ema_restored:
        update_ema(ema, model.module, decay=0)
    else:
        print_rank0("[stage1c-ema] EMA 已从 checkpoint 恢复，跳过 decay=0 覆盖")
    model.train()
    ema.eval()

    training_loop(
        config.training, model, ema, data_loader, optimizer, lr_scheduler,
        ddp_info, amp_context, start_step, cur_step, cur_param_step,
        total_forward_steps, grad_accum_steps, optim_params,
    )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
