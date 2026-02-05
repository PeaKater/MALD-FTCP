import argparse
import math
import os
from pathlib import Path
from typing import Dict, Tuple, Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW

from dataloader import DataConfig, create_dataloaders
from backbone import DiT1D, DiTConfig
from loss import make_ddpm_constants, q_sample, compute_diffusion_loss, compute_struct_aux_loss


def _add_ftcp_ldm_to_syspath() -> None:
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "ftcp_ldm"))


def set_seed(seed: int) -> None:
    """
    设置随机种子。
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_main_process() -> bool:
    """
    是否主进程。
    """
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def ddp_all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """
    对张量做 DDP all-reduce(sum)。

    说明：
        - 若未启用分布式，则原样返回。
        - 用于汇总 epoch 级别的统计量（sum/count），避免只统计单个 rank。
    """
    if dist.is_initialized():
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


def get_scheduled_lr(
    step: int,
    base_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
    schedule: str,
) -> float:
    """
    计算当前 step 的学习率。

    支持：
        - constant: 恒定 base_lr
        - cosine: 线性 warmup + cosine decay 到 base_lr * min_lr_ratio
    """
    if schedule == "constant" or total_steps <= 0:
        return float(base_lr)

    warm = int(max(0, warmup_steps))
    tot = int(max(1, total_steps))
    warm = int(min(warm, tot))

    min_lr_ratio = float(min_lr_ratio)
    if min_lr_ratio < 0.0:
        min_lr_ratio = 0.0
    if min_lr_ratio > 1.0:
        min_lr_ratio = 1.0

    s = int(max(0, step))

    if warm > 0 and s < warm:
        mult = float(s + 1) / float(warm)
        return float(base_lr) * mult

    if tot <= warm:
        return float(base_lr)

    progress = float(s - warm) / float(tot - warm)
    if progress < 0.0:
        progress = 0.0
    if progress > 1.0:
        progress = 1.0

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    mult = min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return float(base_lr) * float(mult)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """
    设置 optimizer 的学习率。
    """
    lr = float(lr)
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def save_ckpt(
    save_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    args: Dict,
    meta: Dict,
) -> None:
    """
    保存 checkpoint。
    """
    if isinstance(model, DDP):
        state = model.module.state_dict()
    else:
        state = model.state_dict()

    ckpt = {
        "epoch": int(epoch),
        "step": int(step),
        "model_state": state,
        "optimizer_state": optimizer.state_dict(),
        "args": args,
        "meta": meta,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, save_path)


def parse_args() -> argparse.Namespace:
    """
    解析训练参数。
    """
    p = argparse.ArgumentParser(description="Latent DiT Diffusion Training (1D latent)")
    p.add_argument("--data_dir", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/data")
    p.add_argument("--latent_type", type=str, default="mu", choices=["mu", "z"])
    p.add_argument("--out_dir", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/ckpt/diff")

    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_schedule", type=str, default="cosine", choices=["constant", "cosine"])
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=0.5)

    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--beta_schedule", type=str, default="cosine", choices=["cosine", "linear"])
    p.add_argument("--pred_type", type=str, default="v", choices=["v", "eps"], help="训练目标：v-pred 或 eps-pred")
    p.add_argument("--p2_gamma", type=float, default=1.0, help="p2(SNR) loss weighting 的 gamma")
    p.add_argument("--p2_k", type=float, default=1.0, help="p2(SNR) loss weighting 的 k")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--drop_all_prob", type=float, default=0.8, help="丢弃所有属性条件的概率（uncond 分支）")
    p.add_argument("--drop_attr_prob", type=float, default=0.1, help="在非 uncond 样本上，逐属性独立丢弃的概率")
    p.add_argument("--latent_norm", action="store_true", help="对 latent 做按维标准化（使用训练集统计量）")

    p.add_argument("--vae_ckpt", type=str, default="")
    p.add_argument("--struct_aux_weight", type=float, default=0.1)
    p.add_argument("--struct_aux_warmup_steps", type=int, default=5000)
    p.add_argument("--struct_aux_ramp", action="store_true")
    p.add_argument("--struct_aux_batch_ratio", type=float, default=0.25)
    p.add_argument("--struct_latt_weight", type=float, default=1.0)
    p.add_argument("--struct_coord_weight", type=float, default=1.0)
    p.add_argument("--struct_coord_loss", type=str, default="mse", choices=["l2", "mse", "huber"])
    p.add_argument("--struct_coord_huber_delta", type=float, default=0.1)
    p.add_argument("--struct_occu_weight", type=float, default=1.0)
    p.add_argument("--struct_nsites_weight", type=float, default=0.0)
    p.add_argument("--struct_row_active_threshold", type=float, default=0.5)
    p.add_argument("--struct_row_active_k", type=float, default=20.0)
    p.add_argument("--struct_repulse_weight", type=float, default=0.0)
    p.add_argument("--struct_repulse_dmin", type=float, default=0.5)
    p.add_argument("--struct_repulse_alpha", type=float, default=20.0)
    p.add_argument("--struct_repulse_max_sites", type=int, default=32)
    p.add_argument("--struct_repulse_use_pred_active", action="store_true")
    p.add_argument("--struct_t_max", type=int, default=200)
    p.add_argument("--val_every", type=int, default=1)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--resume_from", type=str, default="", help="Checkpoint path to resume from")

    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--patch_size", type=int, default=16)

    return p.parse_args()


def main() -> None:
    """
    训练入口：DDP + AMP（可选）。
    """
    args = parse_args()
    set_seed(args.seed)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    data_cfg = DataConfig(
        data_dir=args.data_dir,
        latent_type=args.latent_type,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        include_ftcp=bool(float(args.struct_aux_weight) > 0.0),
    )
    train_loader, val_loader, meta = create_dataloaders(data_cfg, distributed=distributed)

    latent_mean = meta.get("latent_mean", None)
    latent_std = meta.get("latent_std", None)
    if args.latent_norm and (latent_mean is not None) and (latent_std is not None):
        latent_mean = latent_mean.to(device).float()
        latent_std = latent_std.to(device).float()
    else:
        latent_mean = None
        latent_std = None

    use_struct_aux = float(args.struct_aux_weight) > 0.0
    if use_struct_aux and (not str(args.vae_ckpt)):
        raise RuntimeError("struct_aux_weight>0 需要提供 --vae_ckpt")

    vv = None
    layout = None
    norm_params = None
    rows = None
    width_real = 0
    max_sites = 0

    if use_struct_aux:
        _add_ftcp_ldm_to_syspath()
        import validate_vae as vv
        from data.build_FTCP_maskF import get_ftcp_layout_meta

        vae_ckpt = torch.load(str(args.vae_ckpt), map_location="cpu")
        norm_params = vv.get_norm_params_from_ckpt(vae_ckpt)

        dsF = torch.load(Path(args.data_dir) / "dataset_F.pt", map_location="cpu")
        max_elms = int(dsF["max_elms"])
        max_sites = int(dsF["max_sites"])
        layout = get_ftcp_layout_meta(max_elms=max_elms, max_sites=max_sites)
        rows = layout["rows"]
        width_real = int(layout["width_real"])

    mag_vocab = list(meta.get("magnetic_vocab", []))
    mag_unknown_id = None
    for i, v in enumerate(mag_vocab):
        if str(v).lower() == "unknown":
            mag_unknown_id = int(i)
            break

    model_cfg = DiTConfig(
        latent_dim=int(meta["latent_dim"]),
        patch_size=int(args.patch_size),
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        magnetic_num_classes=int(meta["magnetic_num_classes"]),
        magnetic_unknown_id=mag_unknown_id,
        struct_head=use_struct_aux,
        max_sites=int(max_sites),
        width_real=int(width_real),
    )
    model = DiT1D(model_cfg).to(device)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=bool(use_struct_aux),
        )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Resume from checkpoint if provided
    start_epoch = 1
    if args.resume_from and os.path.exists(args.resume_from):
        print(f"Resuming from checkpoint: {args.resume_from}", flush=True)
        ckpt = torch.load(args.resume_from, map_location=device)
        
        if isinstance(model, DDP):
            model.module.load_state_dict(ckpt["model_state"])
        else:
            model.load_state_dict(ckpt["model_state"])
            
        # Optional: Resume optimizer state
        # optimizer.load_state_dict(ckpt["optimizer_state"])
        
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed model from epoch {ckpt['epoch']}. Next epoch will be {start_epoch}.", flush=True)

    base_lr = float(args.lr)
    total_steps = int(args.epochs) * int(len(train_loader))
    warmup_steps = int(min(int(args.warmup_steps), max(0, total_steps)))

    consts = make_ddpm_constants(args.timesteps, device=device, beta_schedule=str(args.beta_schedule))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_main_process():
        global_bs = int(args.batch_size) * int(world_size)
        print(
            "[Config] "
            f"world_size={world_size} global_bs={global_bs} latent_norm={bool(args.latent_norm)} "
            f"timesteps={int(args.timesteps)} schedule={args.beta_schedule} pred={args.pred_type} "
            f"p2_gamma={float(args.p2_gamma)} p2_k={float(args.p2_k)} drop_all_prob={float(args.drop_all_prob)} drop_attr_prob={float(args.drop_attr_prob)} "
            f"struct_aux_weight={float(args.struct_aux_weight)} struct_aux_warmup_steps={int(args.struct_aux_warmup_steps)} "
            f"struct_aux_batch_ratio={float(args.struct_aux_batch_ratio)} struct_t_max={int(args.struct_t_max)} "
            f"struct_w(occu/nsites/repulse)=({float(args.struct_occu_weight)}/{float(getattr(args, 'struct_nsites_weight', 0.0))}/{float(getattr(args, 'struct_repulse_weight', 0.0))}) "
            f"lr={float(args.lr):.3e} wd={float(args.weight_decay):.3e} grad_clip={float(args.grad_clip):.3g} "
            f"d_model={int(args.d_model)} n_layers={int(args.n_layers)} n_heads={int(args.n_heads)} patch_size={int(args.patch_size)}",
            flush=True,
        )

    def _named_params(m: torch.nn.Module):
        if isinstance(m, DDP):
            return m.module.named_parameters()
        return m.named_parameters()

    def get_aux_weight(step_i: int) -> float:
        w = float(args.struct_aux_weight)
        warm = int(args.struct_aux_warmup_steps)
        if warm <= 0:
            return w
        if getattr(args, "struct_aux_ramp", False):
            return w * min(1.0, step_i / float(warm))
        if step_i < warm:
            return 0.0
        return w

    def get_current_struct_weights(epoch: int, args: Any) -> Dict[str, float]:
        w_occu = float(args.struct_occu_weight)
        w_nsites = float(getattr(args, "struct_nsites_weight", 0.0))
        w_coord = float(getattr(args, "struct_coord_weight", 1.0))
        w_latt = float(getattr(args, "struct_latt_weight", 1.0))
        w_repulse = float(getattr(args, "struct_repulse_weight", 0.0))

        
        if epoch <= 100:
            return {
                "occu": 0.0,
                "nsites": 0.0,
                "coord": 0.0,
                "latt": 0.0,
                "repulse": 0.0,
            }
        else:
            return {
                "occu": w_occu,
                "nsites": w_nsites,
                "coord": w_coord,
                "latt": w_latt,
                "repulse": w_repulse,
            }

    step = 0
    if args.resume_from and os.path.exists(args.resume_from):
        step = (start_epoch - 1) * len(train_loader)
    
    best_val = float("inf")

    for epoch in range(start_epoch, args.epochs + 1):
        if distributed and hasattr(train_loader, "sampler") and isinstance(train_loader.sampler, torch.utils.data.distributed.DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        total_loss = 0.0
        total_mse_unweighted = 0.0
        total_aux = 0.0
        total_aux_occu = 0.0
        total_aux_nsites = 0.0
        total_aux_repulse = 0.0
        total_aux_coord = 0.0
        total_aux_latt = 0.0
        n_batches = 0

        for batch in train_loader:
            x0 = batch["x0"].to(device, non_blocking=True).float()
            bg = batch["band_gap"].to(device, non_blocking=True).float()
            fe = batch["formation_energy_per_atom"].to(device, non_blocking=True).float()
            mag = batch["magnetic_type_id"].to(device, non_blocking=True).long()

            if use_struct_aux:
                ftcp_gt = batch["ftcp"].to(device, non_blocking=True).float()
                mask_gt = batch["mask"].to(device, non_blocking=True).bool()

            if latent_mean is not None:
                x0 = (x0 - latent_mean) / latent_std

            B = x0.shape[0]
            t = torch.randint(0, args.timesteps, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            xt = q_sample(x0, t, noise, consts)

            drop_all = (torch.rand((B,), device=device) < float(args.drop_all_prob))
            drop_bg = drop_all | (torch.rand((B,), device=device) < float(args.drop_attr_prob))
            drop_fe = drop_all | (torch.rand((B,), device=device) < float(args.drop_attr_prob))
            drop_mag = drop_all | (torch.rand((B,), device=device) < float(args.drop_attr_prob))

            lr_now = get_scheduled_lr(
                step=step,
                base_lr=base_lr,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                min_lr_ratio=float(args.min_lr_ratio),
                schedule=str(args.lr_schedule),
            )
            set_optimizer_lr(optimizer, lr_now)

            optimizer.zero_grad(set_to_none=True)

            aux_weight = get_aux_weight(step) if use_struct_aux else 0.0
            curr_weights = get_current_struct_weights(epoch, args) if use_struct_aux else {}
            any_aux = sum(curr_weights.values()) > 1e-9 if use_struct_aux else False

            pred = model(
                xt,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop_bg,
                drop_formation_energy=drop_fe,
                drop_magnetic_type=drop_mag,
            )

            loss, mse_unweighted, w, snr = compute_diffusion_loss(
                pred=pred,
                x0=x0,
                noise=noise,
                t=t,
                consts=consts,
                pred_type=str(args.pred_type),
                p2_gamma=float(args.p2_gamma),
                p2_k=float(args.p2_k),
            )

            aux_loss = torch.tensor(0.0, device=device)
            aux_items = {
                "occu": torch.tensor(0.0, device=device),
                "nsites": torch.tensor(0.0, device=device),
                "repulse": torch.tensor(0.0, device=device),
                "coord": torch.tensor(0.0, device=device),
                "latt": torch.tensor(0.0, device=device),
            }
            if use_struct_aux and (aux_weight > 0.0) and any_aux:
                t_max = int(max(0, args.struct_t_max))
                ratio = float(args.struct_aux_batch_ratio)
                ratio = float(min(1.0, max(0.05, ratio)))
                k = int(max(1, int(B * ratio)))
                if k < B:
                    idx = torch.randperm(B, device=device)[:k]
                else:
                    idx = torch.arange(B, device=device)

                t_aux = torch.randint(0, t_max + 1, (idx.numel(),), device=device, dtype=torch.long)
                noise_aux = torch.randn((idx.numel(), x0.shape[1]), device=device)
                x0_aux = x0[idx]

                sqrt_ab_aux = consts["sqrt_alphas_cumprod"][t_aux].unsqueeze(1)
                sqrt_omab_aux = consts["sqrt_one_minus_alphas_cumprod"][t_aux].unsqueeze(1)
                xt_aux = sqrt_ab_aux * x0_aux + sqrt_omab_aux * noise_aux

                _, struct_pred = model(
                    xt_aux,
                    t_aux,
                    band_gap=bg[idx],
                    formation_energy_per_atom=fe[idx],
                    magnetic_type_id=mag[idx],
                    drop_band_gap=drop_bg[idx],
                    drop_formation_energy=drop_fe[idx],
                    drop_magnetic_type=drop_mag[idx],
                    return_struct=True,
                )

                aux_loss, aux_items = compute_struct_aux_loss(
                    struct_pred=struct_pred,
                    ftcp_gt=ftcp_gt[idx],
                    mask_gt=mask_gt[idx],
                    vv=vv,
                    layout=layout,
                    norm_params=norm_params,
                    rows=rows,
                    width_real=width_real,
                    args=args,
                    weights=curr_weights,
                )

            loss = loss + aux_weight * aux_loss

            loss.backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
            optimizer.step()


            total_loss += float(loss.item())
            total_mse_unweighted += float(mse_unweighted.item())
            total_aux += float(aux_loss.item()) if use_struct_aux else 0.0
            if use_struct_aux:
                total_aux_occu += float(aux_items["occu"].item())
                total_aux_nsites += float(aux_items["nsites"].item())
                total_aux_repulse += float(aux_items["repulse"].item())
                total_aux_coord += float(aux_items["coord"].item())
                total_aux_latt += float(aux_items["latt"].item())
            n_batches += 1
            step += 1

        stats = torch.tensor(
            [
                float(total_loss),
                float(total_mse_unweighted),
                float(total_aux),
                float(total_aux_occu),
                float(total_aux_nsites),
                float(total_aux_repulse),
                float(total_aux_coord),
                float(total_aux_latt),
                float(n_batches),
            ],
            device=device,
            dtype=torch.float32,
        )
        stats = ddp_all_reduce_sum(stats)
        denom = float(stats[8].item())
        train_loss_w = float(stats[0].item()) / max(1.0, denom)
        train_mse_u = float(stats[1].item()) / max(1.0, denom)
        train_aux = float(stats[2].item()) / max(1.0, denom)
        train_aux_occu = float(stats[3].item()) / max(1.0, denom)
        train_aux_nsites = float(stats[4].item()) / max(1.0, denom)
        train_aux_repulse = float(stats[5].item()) / max(1.0, denom)
        train_aux_coord = float(stats[6].item()) / max(1.0, denom)
        train_aux_latt = float(stats[7].item()) / max(1.0, denom)
        if is_main_process():
            if use_struct_aux:
                print(
                    f"[Epoch {epoch}] train_loss={train_loss_w:.6f} train_mse_u={train_mse_u:.6f} train_aux={train_aux:.6f} "
                    f"occu={train_aux_occu:.6f} nsites={train_aux_nsites:.6f} repulse={train_aux_repulse:.6f} "
                    f"coord={train_aux_coord:.6f} latt={train_aux_latt:.6f}",
                    flush=True,
                )
            else:
                print(f"[Epoch {epoch}] train_loss_w={train_loss_w:.6f} train_mse_u={train_mse_u:.6f}", flush=True)

        if (epoch % args.val_every) == 0:
            model.eval()
            val_loss = 0.0
            val_mse_unweighted = 0.0
            val_aux = 0.0
            val_aux_occu = 0.0
            val_aux_nsites = 0.0
            val_aux_repulse = 0.0
            val_aux_coord = 0.0
            val_aux_latt = 0.0
            val_n = 0
            with torch.no_grad():
                for batch in val_loader:
                    x0 = batch["x0"].to(device, non_blocking=True).float()
                    bg = batch["band_gap"].to(device, non_blocking=True).float()
                    fe = batch["formation_energy_per_atom"].to(device, non_blocking=True).float()
                    mag = batch["magnetic_type_id"].to(device, non_blocking=True).long()

                    if use_struct_aux:
                        ftcp_gt = batch["ftcp"].to(device, non_blocking=True).float()
                        mask_gt = batch["mask"].to(device, non_blocking=True).bool()

                    if latent_mean is not None:
                        x0 = (x0 - latent_mean) / latent_std

                    B = x0.shape[0]
                    t = torch.randint(0, args.timesteps, (B,), device=device, dtype=torch.long)
                    noise = torch.randn_like(x0)
                    xt = q_sample(x0, t, noise, consts)

                    drop_bg = torch.zeros((B,), device=device, dtype=torch.bool)
                    drop_fe = torch.zeros((B,), device=device, dtype=torch.bool)
                    drop_mag = torch.zeros((B,), device=device, dtype=torch.bool)

                    aux_weight = get_aux_weight(step) if use_struct_aux else 0.0
                    curr_weights = get_current_struct_weights(epoch, args) if use_struct_aux else {}
                    any_aux = sum(curr_weights.values()) > 1e-9 if use_struct_aux else False

                    pred = model(
                        xt,
                        t,
                        band_gap=bg,
                        formation_energy_per_atom=fe,
                        magnetic_type_id=mag,
                        drop_band_gap=drop_bg,
                        drop_formation_energy=drop_fe,
                        drop_magnetic_type=drop_mag,
                    )

                    loss, mse_unweighted, _, _ = compute_diffusion_loss(
                        pred=pred,
                        x0=x0,
                        noise=noise,
                        t=t,
                        consts=consts,
                        pred_type=str(args.pred_type),
                        p2_gamma=float(args.p2_gamma),
                        p2_k=float(args.p2_k),
                    )

                    aux_loss = torch.tensor(0.0, device=device)
                    aux_items = {
                        "occu": torch.tensor(0.0, device=device),
                        "nsites": torch.tensor(0.0, device=device),
                        "repulse": torch.tensor(0.0, device=device),
                        "coord": torch.tensor(0.0, device=device),
                        "latt": torch.tensor(0.0, device=device),
                    }
                    if use_struct_aux and (aux_weight > 0.0) and any_aux:
                        t_max = int(max(0, args.struct_t_max))
                        ratio = float(args.struct_aux_batch_ratio)
                        ratio = float(min(1.0, max(0.05, ratio)))
                        k = int(max(1, int(B * ratio)))
                        if k < B:
                            idx = torch.randperm(B, device=device)[:k]
                        else:
                            idx = torch.arange(B, device=device)

                        t_aux = torch.randint(0, t_max + 1, (idx.numel(),), device=device, dtype=torch.long)
                        noise_aux = torch.randn((idx.numel(), x0.shape[1]), device=device)
                        x0_aux = x0[idx]

                        sqrt_ab_aux = consts["sqrt_alphas_cumprod"][t_aux].unsqueeze(1)
                        sqrt_omab_aux = consts["sqrt_one_minus_alphas_cumprod"][t_aux].unsqueeze(1)
                        xt_aux = sqrt_ab_aux * x0_aux + sqrt_omab_aux * noise_aux

                        _, struct_pred = model(
                            xt_aux,
                            t_aux,
                            band_gap=bg[idx],
                            formation_energy_per_atom=fe[idx],
                            magnetic_type_id=mag[idx],
                            drop_band_gap=drop_bg[idx],
                            drop_formation_energy=drop_fe[idx],
                            drop_magnetic_type=drop_mag[idx],
                            return_struct=True,
                        )

                        aux_loss, aux_items = compute_struct_aux_loss(
                            struct_pred=struct_pred,
                            ftcp_gt=ftcp_gt[idx],
                            mask_gt=mask_gt[idx],
                            vv=vv,
                            layout=layout,
                            norm_params=norm_params,
                            rows=rows,
                            width_real=width_real,
                            args=args,
                            weights=curr_weights,
                        )

                    loss = loss + aux_weight * aux_loss

                    val_loss += float(loss.item())
                    val_mse_unweighted += float(mse_unweighted.item())
                    val_aux += float(aux_loss.item()) if use_struct_aux else 0.0
                    if use_struct_aux:
                        val_aux_occu += float(aux_items["occu"].item())
                        val_aux_nsites += float(aux_items["nsites"].item())
                        val_aux_repulse += float(aux_items["repulse"].item())
                        val_aux_coord += float(aux_items["coord"].item())
                        val_aux_latt += float(aux_items["latt"].item())
                    val_n += 1

            vstats = torch.tensor(
                [
                    float(val_loss),
                    float(val_mse_unweighted),
                    float(val_aux),
                    float(val_aux_occu),
                    float(val_aux_nsites),
                    float(val_aux_repulse),
                    float(val_aux_coord),
                    float(val_aux_latt),
                    float(val_n),
                ],
                device=device,
                dtype=torch.float32,
            )
            vstats = ddp_all_reduce_sum(vstats)
            vden = float(vstats[8].item())
            val_loss_w = float(vstats[0].item()) / max(1.0, vden)
            val_mse_u = float(vstats[1].item()) / max(1.0, vden)
            val_aux_m = float(vstats[2].item()) / max(1.0, vden)
            val_aux_occu = float(vstats[3].item()) / max(1.0, vden)
            val_aux_nsites = float(vstats[4].item()) / max(1.0, vden)
            val_aux_repulse = float(vstats[5].item()) / max(1.0, vden)
            val_aux_coord = float(vstats[6].item()) / max(1.0, vden)
            val_aux_latt = float(vstats[7].item()) / max(1.0, vden)

            if is_main_process():
                if use_struct_aux:
                    print(
                        f"[Epoch {epoch}] val_loss={val_loss_w:.6f} val_mse_u={val_mse_u:.6f} val_aux={val_aux_m:.6f} "
                        f"occu={val_aux_occu:.6f} nsites={val_aux_nsites:.6f} repulse={val_aux_repulse:.6f} "
                        f"coord={val_aux_coord:.6f} latt={val_aux_latt:.6f}",
                        flush=True,
                    )
                else:
                    print(f"[Epoch {epoch}] val_loss_w={val_loss_w:.6f} val_mse_u={val_mse_u:.6f}", flush=True)

                if (epoch % args.save_every) == 0:
                    save_ckpt(
                        out_dir / f"diff_epoch{epoch:03d}_val{val_loss_w:.6f}.pt",
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        step=step,
                        args=vars(args),
                        meta=meta,
                    )
                    print("saved epoch", flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()