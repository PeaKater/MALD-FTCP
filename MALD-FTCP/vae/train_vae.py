import os
import argparse
import math
from pathlib import Path
from typing import Tuple

import torch
import torch.distributed as dist
from torch.fx.experimental.symbolic_shapes import has_free_symbols
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataloader import DataConfig, create_dataloaders
from data.build_FTCP_maskF import get_ftcp_layout_meta
from vae import VAE


_LAYOUT_META = None


def parse_args():
    """
    解析命令行参数。
    """
    parser = argparse.ArgumentParser(description="FTCP VAE training")

    parser.add_argument("--dataset", type=str, default="data/dataset_F.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_patience", type=int, default=30, help="验证集 loss 连续多少个 epoch 不提升后降低学习率")
    parser.add_argument("--lr_factor", type=float, default=0.8, help="学习率降低倍数，例如 0.5 表示减半")
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--beta", type=float, default=1.0, help="KL 损失最终权重")
    parser.add_argument(
        "--pretrain_epochs",
        type=int,
        default=0,
        help="仅重建训练的 epoch 数（beta=0 且使用 mu 做确定性解码）",
    )
    parser.add_argument(
        "--kl_warmup_epochs",
        type=int,
        default=10,
        help="KL warmup 所用的 epoch 数（从 pretrain 结束后开始计数）；0 表示关闭 warmup",
    )
    parser.add_argument(
        "--kl_free_bits",
        type=float,
        default=0.0,
        help="KL free-bits 阈值（对每个 latent 维度的最小 KL）",
    )
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints")

    return parser.parse_args()


def set_seed(seed: int):
    """
    设定随机种子，以便复现实验。
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def vae_loss(x, x_hat, mu, logvar, mask, beta: float = 1.0, free_bits: float = 0.0):
    """基于 FTCP block 的 mask-aware VAE 损失。

    - decoder 输出 raw logits（不做整表 sigmoid）
    - ELM / SITE_OCCU：按分类做 CrossEntropy（使用 logits）
    - 其它连续块：在 loss 内对 logits 做 sigmoid 后，再做 MSE / 环状 MSE
    - block 内：masked mean；block 间：等权平均；KL：beta * (free-bits 后的 KL)
    """
    if _LAYOUT_META is None:
        raise RuntimeError("_LAYOUT_META 未初始化，请在训练入口中先基于数据集调用 get_ftcp_layout_meta")

    rows = _LAYOUT_META["rows"]
    width_real = _LAYOUT_META["width_real"]

    B, H, W = x.shape
    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    def masked_mean(loss_block: torch.Tensor, mask_block: torch.Tensor):
        mask_bool = mask_block.bool()
        if not mask_bool.any():
            return None
        return loss_block[mask_bool].mean()

    block_losses = []
    loss_ele = None
    loss_latt = None
    loss_sc = None
    loss_so = None
    loss_ep_real = None
    loss_g = None
    loss_F = None

    # 1) 元素块 ELM: 按列做分类（ne 列，每列在 n_total_elms 行上 one-hot）
    r_ELM_s, r_ELM_e = rows["ELM"]
    ele_x = x[:, r_ELM_s:r_ELM_e, c0:c1]
    ele_logits = x_hat[:, r_ELM_s:r_ELM_e, c0:c1]
    ele_mask = mask[:, r_ELM_s:r_ELM_e, c0:c1]
    valid_cols = ele_mask.any(dim=1)
    if valid_cols.any():
        ele_logits_ce = ele_logits.permute(0, 2, 1).reshape(-1, ele_logits.shape[1])
        ele_target_ce = ele_x.permute(0, 2, 1).argmax(dim=-1).reshape(-1)
        ce_ele = F.cross_entropy(ele_logits_ce, ele_target_ce, reduction="none", label_smoothing=0.02).view(B, -1)
        loss_ele = masked_mean(ce_ele, valid_cols)
        if loss_ele is not None:
            K = ele_logits.shape[1]
            H_floor = -(1-0.02) * math.log(1-0.02) - 0.02*math.log(0.02/(K-1))
            loss_ele_excess = torch.clamp(loss_ele-H_floor, min=0.0)
            block_losses.append(loss_ele_excess)

    # 2) 晶格长度与角度: 连续标量，在 logits 上做 sigmoid 后回归
    r_LATT_s, r_LATT_e = rows["LATT"]
    latt_x = x[:, r_LATT_s:r_LATT_e, c0 : c0 + 3]
    latt_x_hat = torch.sigmoid(x_hat[:, r_LATT_s:r_LATT_e, c0 : c0 + 3])
    latt_mask = mask[:, r_LATT_s:r_LATT_e, c0 : c0 + 3]
    if latt_mask.any():
        mse_latt = (latt_x_hat - latt_x) ** 2
        loss_latt = masked_mean(mse_latt, latt_mask)
        if loss_latt is not None:
            block_losses.append(loss_latt)

    # 3) 原子坐标 SITE_COOR: 分数坐标 [0,1]，sigmoid 后做环状误差
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    sc_x = x[:, r_SC_s:r_SC_e, c0 : c0 + 3]
    sc_x_hat = torch.sigmoid(x_hat[:, r_SC_s:r_SC_e, c0 : c0 + 3])
    sc_mask = mask[:, r_SC_s:r_SC_e, c0 : c0 + 3]
    if sc_mask.any():
        delta = sc_x_hat - sc_x
        delta = (delta + 0.5) % 1.0 - 0.5

        delta_norm = torch.linalg.vector_norm(delta, dim=-1)
        valid_sites = sc_mask.any(dim=-1)
        loss_map = F.smooth_l1_loss(
            delta_norm,
            torch.zeros_like(delta_norm),
            beta=0.05,
            reduction="none",
        )

        loss_sc = masked_mean(loss_map, valid_sites) #* (2.5 / 3.0)
        if loss_sc is not None:
            block_losses.append(loss_sc)

    # 4) 占位矩阵 SITE_OCCU: 每个 site 在元素列上做分类（CrossEntropy, logits）
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    so_x = x[:, r_SO_s:r_SO_e, c0:c1]
    so_logits = x_hat[:, r_SO_s:r_SO_e, c0:c1]
    so_mask = mask[:, r_SO_s:r_SO_e, c0:c1]
    valid_rows = so_mask.any(dim=-1)
    if valid_rows.any():
        valid_cols = so_mask.any(dim=1)
        so_logits = so_logits.masked_fill(~valid_cols.unsqueeze(1), -1e9)
        so_logits_ce = so_logits.reshape(-1, so_logits.shape[-1])
        so_target_ce = so_x.argmax(dim=-1).reshape(-1)
        ce_so = F.cross_entropy(so_logits_ce, so_target_ce, reduction="none").view(B, -1)
        loss_so = masked_mean(ce_so, valid_rows)
        if loss_so is not None:
            block_losses.append(loss_so)

    # 5) 元素属性 ELM_PROP（实空间部分）: 连续特征，在 logits 上做 sigmoid 后回归
    r_EP_s, r_EP_e = rows["ELM_PROP"]
    ep_real_x = x[:, r_EP_s:r_EP_e, c0:c1]
    ep_real_x_hat = torch.sigmoid(x_hat[:, r_EP_s:r_EP_e, c0:c1])
    ep_real_mask = mask[:, r_EP_s:r_EP_e, c0:c1]
    if ep_real_mask.any():
        mse_ep_real = (ep_real_x_hat - ep_real_x) ** 2
        loss_ep_real = masked_mean(mse_ep_real, ep_real_mask)
        if loss_ep_real is not None:
            block_losses.append(loss_ep_real)

    # 6) 倒空间 g 行: g_hkl，连续标量，在 logits 上做 sigmoid 后回归
    r_g = r_SO_e
    g_x = x[:, r_g : r_g + 1, c2:c3]
    g_x_hat = torch.sigmoid(x_hat[:, r_g : r_g + 1, c2:c3])
    g_mask = mask[:, r_g : r_g + 1, c2:c3]
    if g_mask.any():
        mse_g = (g_x_hat - g_x) ** 2
        loss_g = masked_mean(mse_g, g_mask)
        if loss_g is not None:
            block_losses.append(loss_g)

    # 7) 倒空间 F_hkl 行: 连续特征，在 logits 上做 sigmoid 后回归
    F_x = x[:, r_EP_s:r_EP_e, c2:c3]
    F_x_hat = torch.sigmoid(x_hat[:, r_EP_s:r_EP_e, c2:c3])
    F_mask = mask[:, r_EP_s:r_EP_e, c2:c3]
    if F_mask.any():
        mse_F = (F_x_hat - F_x) ** 2
        loss_F = masked_mean(mse_F, F_mask)
        if loss_F is not None:
            block_losses.append(loss_F)

    if not block_losses:
        recon_loss = torch.tensor(0.0, device=x.device)
    else:
        recon_loss = torch.stack(block_losses).mean()

    kld_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0.0:
        kld_per_dim = torch.clamp(kld_per_dim, min=free_bits)

    kld = kld_per_dim.mean(dim=1).mean()

    loss = recon_loss + beta * kld

    block_loss_dict = {
        "elm_excess": loss_ele_excess,
        "latt": loss_latt,
        "coord": loss_sc,
        "occu": loss_so,
        "ep_real": loss_ep_real,
        "g": loss_g,
        "F": loss_F,
    }
    return loss, recon_loss, kld, block_loss_dict


def train_one_epoch(
    model: torch.nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    beta: float,
    free_bits: float,
    world_size: int,
    use_mu_decode: bool,
):
    """
    训练一个 epoch。
    """
    model.train()
    total_loss = 0.0
    total_recon = 0.0
    total_kld = 0.0
    num_batches = 0

    block_keys = ["elm", "latt", "coord", "occu", "ep_real", "g", "F"]
    total_block = {k: 0.0 for k in block_keys}

    for x, mask in dataloader:
        x = x.to(device).float()
        mask = mask.to(device)

        x_hat, mu, logvar, _ = model(x, mask)
        if use_mu_decode:
            vae_mod = model.module if isinstance(model, DDP) else model
            x_hat = vae_mod.decode(mu)

        loss, recon_loss, kld, block_loss_dict = vae_loss(
            x, x_hat, mu, logvar, mask, beta=beta, free_bits=free_bits
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kld += kld.item()
        for k in block_keys:
            v = block_loss_dict.get(k, None)
            if v is not None:
                total_block[k] += float(v.item())
        num_batches += 1

    avg_loss = total_loss / max(1, num_batches)
    avg_recon = total_recon / max(1, num_batches)
    avg_kld = total_kld / max(1, num_batches)
    avg_block = {k: total_block[k] / max(1, num_batches) for k in block_keys}

    # 只在 rank0 上打印
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        block_str = " ".join([f"{k}={avg_block[k]:.4f}" for k in block_keys])
        print(
            f"[Epoch {epoch}] Train loss={avg_loss:.4f} "
            f"recon={avg_recon:.4f} kld={avg_kld:.4f} "
            f"(beta={beta:.4f}, free_bits={free_bits:.5f}, blocks: {block_str})"
        )

    return avg_loss, avg_recon, avg_kld


def validate(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    epoch: int,
    beta: float,
    free_bits: float,
    use_mu_decode: bool,
):
    """
    在验证集上评估。
    """
    model.eval()
    total_loss = 0.0
    total_recon = 0.0
    total_kld = 0.0
    num_batches = 0

    block_keys = ["elm", "latt", "coord", "occu", "ep_real", "g", "F"]
    total_block = {k: 0.0 for k in block_keys}

    with torch.no_grad():
        for x, mask in dataloader:
            x = x.to(device).float()
            mask = mask.to(device)

            x_hat, mu, logvar, _ = model(x, mask)
            if use_mu_decode:
                vae_mod = model.module if isinstance(model, DDP) else model
                x_hat = vae_mod.decode(mu)
            loss, recon_loss, kld, block_loss_dict = vae_loss(
                x, x_hat, mu, logvar, mask, beta=beta, free_bits=free_bits
            )

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kld += kld.item()
            for k in block_keys:
                v = block_loss_dict.get(k, None)
                if v is not None:
                    total_block[k] += float(v.item())
            num_batches += 1

    avg_loss = total_loss / max(1, num_batches)
    avg_recon = total_recon / max(1, num_batches)
    avg_kld = total_kld / max(1, num_batches)
    avg_block = {k: total_block[k] / max(1, num_batches) for k in block_keys}

    if (not dist.is_initialized()) or dist.get_rank() == 0:
        block_str = " ".join([f"{k}={avg_block[k]:.4f}" for k in block_keys])
        print(
            f"\t\tVal   loss={avg_loss:.4f} "
            f"recon={avg_recon:.4f} kld={avg_kld:.4f} "
            f"(beta={beta:.4f}, free_bits={free_bits:.5f}, blocks: {block_str})"
        )

    return avg_loss, avg_recon, avg_kld


def main():
    """
    分布式 VAE 训练入口。
    """
    args = parse_args()
    set_seed(args.seed)

    # 通过 torchrun 提供的环境变量确定分布式信息
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # 数据加载
    dataset_path = args.dataset
    if not Path(dataset_path).is_absolute():
        dataset_path = str(Path(__file__).resolve().parent / dataset_path)

    data_cfg = DataConfig(
        dataset_path=dataset_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
    )

    train_loader, val_loader = create_dataloaders(
        data_cfg,
        distributed=distributed,
    )

    # 初始化基于 FTCP 布局的全局元信息，用于 block-wise 重建损失
    base_dataset = train_loader.dataset
    if isinstance(base_dataset, torch.utils.data.Subset):
        base_dataset = base_dataset.dataset
    global _LAYOUT_META
    _LAYOUT_META = get_ftcp_layout_meta(
        max_elms=base_dataset.max_elms,
        max_sites=base_dataset.max_sites,
    )

    # 从 dataset 里推断 H, W
    sample_x, _ = next(iter(train_loader))
    _, H, W = sample_x.shape

    # 构建 VAE
    model = VAE(
        channel_dim=H,
        input_dim=W,
        embedding_dim=args.embedding_dim,
        latent_dim=args.latent_dim,
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    #optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias") or "gn" in name.lower() or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4},
        {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9,0.999),
        eps=1e-8,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        verbose=((not dist.is_initialized()) or dist.get_rank() == 0),
    )

    # 只在 rank0 上创建保存目录
    save_dir = Path(args.save_dir)
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        save_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        if distributed:
            # DDP 需要在每个 epoch 设置下 sampler 的随机种子
            if isinstance(train_loader.sampler, torch.utils.data.distributed.DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

        if epoch <= args.pretrain_epochs:
            beta_eff = 0.0
            use_mu_decode = True
        else:
            use_mu_decode = False
            if args.kl_warmup_epochs > 0:
                warmup_epoch = epoch - args.pretrain_epochs
                warmup_ratio = min(1.0, warmup_epoch / args.kl_warmup_epochs)
            else:
                warmup_ratio = 1.0
            beta_eff = args.beta * warmup_ratio

        train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            beta=beta_eff,
            free_bits=args.kl_free_bits,
            world_size=world_size,
            use_mu_decode=use_mu_decode,
        )

        val_loss, _, _ = validate(
            model=model,
            dataloader=val_loader,
            device=device,
            epoch=epoch,
            beta=beta_eff,
            free_bits=args.kl_free_bits,
            use_mu_decode=use_mu_decode,
        )

        # 根据验证集 loss 调整学习率
        scheduler.step(val_loss)
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"\t\t当前学习率: {current_lr:.6e}")

        # 只在 rank0 上保存模型
        is_main = (not dist.is_initialized()) or dist.get_rank() == 0
        if is_main and val_loss < best_val_loss and epoch >= (args.pretrain_epochs + args.kl_warmup_epochs):
            best_val_loss = val_loss
            save_path = save_dir / f"vae_epoch{epoch:03d}_val{val_loss:.4f}.pt"

            # 从训练集底层 FTCPDataset 中获取归一化参数
            base_dataset = train_loader.dataset
            if isinstance(base_dataset, torch.utils.data.Subset):
                base_dataset = base_dataset.dataset

            length_min = getattr(base_dataset, "length_min", None)
            length_max = getattr(base_dataset, "length_max", None)
            F_min = getattr(base_dataset, "F_min", None)
            F_max = getattr(base_dataset, "F_max", None)
            angle_scale = getattr(base_dataset, "angle_scale", None)

            ckpt = {
                "epoch": epoch,
                "model_state": model.module.state_dict() if isinstance(model, DDP) else model.state_dict(),
                "args": vars(args),
                "H": H,
                "W": W,
            }
            if length_min is not None and length_max is not None:
                ckpt["length_min"] = length_min.cpu()
                ckpt["length_max"] = length_max.cpu()
            if F_min is not None and F_max is not None:
                ckpt["F_min"] = F_min.cpu()
                ckpt["F_max"] = F_max.cpu()
            if angle_scale is not None:
                ckpt["angle_scale"] = float(angle_scale)

            torch.save(ckpt, save_path)
            print(f"更新最优模型")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()