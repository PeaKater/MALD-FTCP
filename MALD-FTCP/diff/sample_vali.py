import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _add_paths() -> None:
    """
    将项目根目录加入 sys.path，确保 ftcp_ldm 作为包可被导入。
    """
    this_dir = Path(__file__).resolve().parent
    project_root = this_dir.parent
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(this_dir))


def parse_scales(s: str) -> List[float]:
    return [float(x) for x in str(s).split(",") if str(x).strip() != ""]


def fmt_scale(x: float) -> str:
    if abs(x - int(x)) < 1e-8:
        return str(int(x))
    return str(x)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    """
    线性 beta schedule（需与训练保持一致）。
    """
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine beta schedule（需与训练保持一致）。
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(min=1e-8, max=0.999)


def lattice_from_lengths_angles(lengths: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    a, b, c = lengths[:, 0], lengths[:, 1], lengths[:, 2]
    alpha = angles_deg[:, 0] * math.pi / 180.0
    beta = angles_deg[:, 1] * math.pi / 180.0
    gamma = angles_deg[:, 2] * math.pi / 180.0

    cos_a, cos_b, cos_g = torch.cos(alpha), torch.cos(beta), torch.cos(gamma)
    sin_g = torch.sin(gamma).clamp(min=1e-6)

    a_vec = torch.stack([a, torch.zeros_like(a), torch.zeros_like(a)], dim=-1)

    b_x = b * cos_g
    b_y = b * sin_g
    b_vec = torch.stack([b_x, b_y, torch.zeros_like(b)], dim=-1)

    c_x = c * cos_b
    c_y = c * (cos_a - cos_b * cos_g) / sin_g
    c_z_sq = (c ** 2 - c_x ** 2 - c_y ** 2).clamp(min=1e-8)
    c_z = torch.sqrt(c_z_sq)
    c_vec = torch.stack([c_x, c_y, c_z], dim=-1)

    return torch.stack([a_vec, b_vec, c_vec], dim=1)


def make_ddpm_constants(timesteps: int, device: torch.device, beta_schedule: str) -> Dict[str, torch.Tensor]:
    """
    构造 DDPM 采样所需常量。

    参数:
        timesteps: 扩散步数
        device: 设备
        beta_schedule: "linear" 或 "cosine"（需与训练保持一致）
    """
    if beta_schedule == "cosine":
        betas = cosine_beta_schedule(timesteps)
    elif beta_schedule == "linear":
        betas = linear_beta_schedule(timesteps)
    else:
        raise ValueError("beta_schedule must be 'linear' or 'cosine'")

    betas = betas.to(device)
    alphas = 1.0 - betas
    ab = torch.cumprod(alphas, dim=0)
    ab_prev = torch.cat([torch.ones(1, device=device), ab[:-1]], dim=0)

    sqrt_recip_alpha = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_ab = torch.sqrt(1.0 - ab)
    sqrt_ab = torch.sqrt(ab)

    posterior_var = betas * (1.0 - ab_prev) / (1.0 - ab)
    posterior_log_var_clipped = torch.log(posterior_var.clamp(min=1e-20))

    return {
        "betas": betas,
        "alphas": alphas,
        "ab": ab,
        "ab_prev": ab_prev,
        "sqrt_recip_alpha": sqrt_recip_alpha,
        "sqrt_one_minus_ab": sqrt_one_minus_ab,
        "sqrt_ab": sqrt_ab,
        "posterior_var": posterior_var,
        "posterior_log_var_clipped": posterior_log_var_clipped,
    }


def refine_structure(
    coords: torch.Tensor,
    lat: torch.Tensor,
    mask: torch.Tensor,
    dmin: float = 0.5,
    steps: int = 100,
    lr: float = 1e-2,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Simple gradient descent to minimize repulsion
    coords: (B, N, 3) fractional
    lat: (B, 3, 3) lattice basis
    mask: (B, N) valid atom mask
    """
    with torch.enable_grad():
        coords = coords.detach().clone().to(device)
        lat = lat.detach().clone().to(device)
        mask = mask.detach().clone().to(device)
        
        coords.requires_grad_(True)
        opt = torch.optim.Adam([coords], lr=lr)
        
        B, N, _ = coords.shape
        
        # Pre-compute pair mask
        site_valid_f = mask.float()
        pair_mask = (site_valid_f[:, :, None] * site_valid_f[:, None, :]).bool()
        triu = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
        final_mask = pair_mask & triu.unsqueeze(0)
        
        for i in range(steps):
            opt.zero_grad()
            
            # 1. Calculate Distances
            delta = coords[:, :, None, :] - coords[:, None, :, :]
            delta = (delta + 0.5) % 1.0 - 0.5
            cart = torch.einsum("bijc,bcd->bijd", delta, lat)
            dist_mat = torch.linalg.vector_norm(cart, dim=-1)
            
            # 2. Repulse Loss
            # Penalize < dmin
            viol = F.relu(dmin - dist_mat) 
            
            loss_repulse = (viol * final_mask.float()).sum()
            
            loss = loss_repulse
            
            if loss.item() < 1e-4:
                break
                
            loss.backward()
            opt.step()
            
        return coords.detach()


def ddpm_sample(
    model: nn.Module,
    consts: Dict[str, torch.Tensor],
    shape: Tuple[int, int],
    cond: Dict[str, torch.Tensor],
    guidance_scale: float,
    pred_type: str,
    struct_cond: Dict[str, torch.Tensor] = None,
    struct_guidance_scale: float = 0.0,
    struct_t_max: int = 0,
    struct_guidance_occu_weight: float = 1.0,
    struct_guidance_nsites_weight: float = 0.0,
    struct_guidance_step_size: float = 1e-2,
    struct_guidance_repulse_weight: float = 0.0,
    struct_guidance_repulse_dmin: float = 0.5,
    struct_guidance_repulse_alpha: float = 20.0,
    struct_guidance_row_active_threshold: float = 0.5,
    struct_guidance_row_active_k: float = 20.0,
    struct_guidance_repulse_use_pred_active: bool = False,
    struct_guidance_pair_weight_eps: float = 0.05,
) -> torch.Tensor:
    device = consts["betas"].device
    print(f"ddpm_sample: device={device}", flush=True)
    B, D = shape
    x = torch.randn((B, D), device=device)

    timesteps = int(consts["betas"].shape[0])
    print(f"ddpm_sample: timesteps={timesteps}", flush=True)
    for ti in reversed(range(timesteps)):
        if ti % 100 == 0:
             print(f"  step {ti}/{timesteps}", flush=True)
        if ti % 50 == 0:
            x_norm = float(x.norm().item())
            x_std = float(x.std().item())
            print(f"[sample] t={ti} x_norm={x_norm:.6f} x_std={x_std:.6f}", flush=True)
        t = torch.full((B,), ti, device=device, dtype=torch.long)

        bg = cond["band_gap"]
        fe = cond["formation_energy_per_atom"]
        mag = cond["magnetic_type_id"]

        drop0 = torch.zeros((B,), device=device, dtype=torch.bool)
        drop1 = torch.ones((B,), device=device, dtype=torch.bool)

        do_struct = (struct_cond is not None) and (float(struct_guidance_scale) > 0.0) and (ti <= int(struct_t_max))
        if do_struct:
            x_in = x.detach().requires_grad_(True)
            out_cond, struct_pred = model(
                x_in,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop0,
                drop_formation_energy=drop0,
                drop_magnetic_type=drop0,
                return_struct=True,
            )
            with torch.no_grad():
                out_uncond = model(
                    x_in,
                    t,
                    band_gap=bg,
                    formation_energy_per_atom=fe,
                    magnetic_type_id=mag,
                    drop_band_gap=drop1,
                    drop_formation_energy=drop1,
                    drop_magnetic_type=drop1,
                )

            sqrt_ab_t = consts["sqrt_ab"][t].unsqueeze(1)
            sqrt_omab_t = consts["sqrt_one_minus_ab"][t].unsqueeze(1)
            out_cond = out_cond.detach()
            out_uncond = out_uncond.detach()
            if pred_type == "v":
                eps_cond = sqrt_omab_t * x_in + sqrt_ab_t * out_cond
                eps_uncond = sqrt_omab_t * x_in + sqrt_ab_t * out_uncond
            else:
                eps_cond = out_cond
                eps_uncond = out_uncond

            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            occu_gt = struct_cond["occu_gt"]
            occu_mask = struct_cond["occu_mask"]
            coord_mask = struct_cond["coord_mask"]

            latt_hat = struct_pred["latt"]
            coord_hat = struct_pred["coord"]
            occu_logits = struct_pred["occu_logits"]

            valid_rows = occu_mask.any(dim=-1)
            active_gt = occu_gt.max(dim=-1).values > 0.5
            if bool(valid_rows.any().item()):
                valid_cols = occu_mask.any(dim=1)
                neg_inf = torch.finfo(occu_logits.dtype).min
                occu_logits_ce = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)
                occu_logits_ce = occu_logits_ce.reshape(-1, occu_logits_ce.shape[-1])
                occu_target = occu_gt.argmax(dim=-1).reshape(-1)
                ce = F.cross_entropy(occu_logits_ce, occu_target, reduction="none").view(occu_gt.shape[0], -1)
                if bool(active_gt.any().item()):
                    aux_occu = ce[active_gt].mean()
                else:
                    aux_occu = torch.tensor(0.0, device=device)
            else:
                aux_occu = torch.tensor(0.0, device=device)

            nsites_loss = torch.tensor(0.0, device=device)
            if float(struct_guidance_nsites_weight) > 0.0 and bool(valid_rows.any().item()):
                valid_cols = occu_mask.any(dim=1)
                neg_inf = torch.finfo(occu_logits.dtype).min
                so_logits = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)
                so_prob = torch.softmax(so_logits, dim=-1)
                row_max = so_prob.max(dim=-1).values
                thr = float(struct_guidance_row_active_threshold)
                kappa = float(struct_guidance_row_active_k)
                row_p = torch.sigmoid(kappa * (row_max - thr))
                target = active_gt.float()
                mask = valid_rows.float()
                eps = 1e-6
                row_p = row_p.clamp(min=eps, max=1.0 - eps)
                bce = -(target * torch.log(row_p) + (1 - target) * torch.log(1 - row_p))
                nsites_loss = (bce * mask).sum() / mask.sum().clamp(min=1.0)

            repulse_loss = torch.tensor(0.0, device=device)
            if float(struct_guidance_repulse_weight) > 0.0:
                length_min = struct_cond["length_min"]
                length_max = struct_cond["length_max"]
                angle_scale = struct_cond["angle_scale"]
                denom_len = (length_max - length_min).clamp(min=1e-8)

                lengths = latt_hat[:, 0, :] * denom_len.view(1, 3) + length_min.view(1, 3)
                angles = latt_hat[:, 1, :] * float(angle_scale)
                lat = lattice_from_lengths_angles(lengths, angles).to(coord_hat.dtype)

                coords = coord_hat
                site_valid = coord_mask.any(dim=-1)

                if bool(struct_guidance_repulse_use_pred_active):
                    valid_cols = occu_mask.any(dim=1)
                    neg_inf = torch.finfo(occu_logits.dtype).min
                    so_logits = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)
                    so_prob = torch.softmax(so_logits, dim=-1)
                    row_max = so_prob.max(dim=-1).values
                    thr = float(struct_guidance_row_active_threshold)
                    kappa = float(struct_guidance_row_active_k)
                    row_p = torch.sigmoid(kappa * (row_max - thr))
                    site_valid = site_valid & (row_p > 0.5)

                delta = coords[:, :, None, :] - coords[:, None, :, :]
                delta = (delta + 0.5) % 1.0 - 0.5
                cart = torch.einsum("bijc,bcd->bijd", delta, lat)
                dist_mat = torch.linalg.vector_norm(cart, dim=-1)

                eye = torch.eye(dist_mat.shape[1], device=device, dtype=torch.bool).unsqueeze(0)
                dist_mat = dist_mat.masked_fill(eye, torch.finfo(dist_mat.dtype).max)

                triu = torch.triu(torch.ones_like(dist_mat, dtype=torch.bool), diagonal=1)
                site_valid_f = site_valid.float()
                pair_w = site_valid_f[:, :, None] * site_valid_f[:, None, :]
                if bool(struct_guidance_repulse_use_pred_active):
                    pair_w = pair_w * (row_p[:, :, None] * row_p[:, None, :])
                eps_w = float(struct_guidance_pair_weight_eps)
                pair_mask = (pair_w > eps_w) & triu

                masked_dist = dist_mat.masked_fill(~pair_mask, torch.finfo(dist_mat.dtype).max)
                min_dist = masked_dist.view(masked_dist.shape[0], -1).min(dim=1).values
                has_pair = pair_mask.view(pair_mask.shape[0], -1).any(dim=1)

                dmin = float(struct_guidance_repulse_dmin)
                alpha = float(struct_guidance_repulse_alpha)

                # --- Dense Repulse Loss (Updated to match training) ---
                # Calculate violation for all pairs: softplus(alpha * (dmin - dist))
                x_viol = (dmin - masked_dist) * alpha
                x_viol = x_viol.clamp(max=50.0)
                viol = F.softplus(x_viol)

                # Weighted squared penalty
                penalty = (viol ** 2) * pair_w
                penalty = penalty.masked_fill(~pair_mask, 0.0)

                # Normalize per sample
                denom = pair_w.masked_fill(~pair_mask, 0.0).sum(dim=(1, 2)).clamp(min=1.0)
                repulse_loss = (penalty.sum(dim=(1, 2)) / denom).mean()

                # --- Volume Penalty (Updated to match training) ---
                vol = torch.det(lat.float()).abs()
                vol_min = 20.0
                vol_viol = F.relu(vol_min - vol)
                vol_loss = (vol_viol ** 2).mean()

                repulse_loss = repulse_loss + vol_loss

            struct_loss = (
                float(struct_guidance_occu_weight) * aux_occu
                + float(struct_guidance_nsites_weight) * nsites_loss
                + float(struct_guidance_repulse_weight) * repulse_loss
            )
            grad = torch.autograd.grad(struct_loss, x_in, retain_graph=False, create_graph=False)[0]
            if ti % 50 == 0:
                grad_norm = float(grad.norm().item())
                print(f"[struct_guidance] t={ti} grad_norm={grad_norm:.6f}", flush=True)
            step_size = float(struct_guidance_step_size)
            x = (x_in - step_size * struct_guidance_scale * grad).detach()

            out_cond = model(
                x,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop0,
                drop_formation_energy=drop0,
                drop_magnetic_type=drop0,
            )
            out_uncond = model(
                x,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop1,
                drop_formation_energy=drop1,
                drop_magnetic_type=drop1,
            )

            sqrt_ab_t = consts["sqrt_ab"][t].unsqueeze(1)
            sqrt_omab_t = consts["sqrt_one_minus_ab"][t].unsqueeze(1)
            if pred_type == "v":
                eps_cond = sqrt_omab_t * x + sqrt_ab_t * out_cond
                eps_uncond = sqrt_omab_t * x + sqrt_ab_t * out_uncond
            else:
                eps_cond = out_cond
                eps_uncond = out_uncond

            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        else:
            out_cond = model(
                x,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop0,
                drop_formation_energy=drop0,
                drop_magnetic_type=drop0,
            )
            out_uncond = model(
                x,
                t,
                band_gap=bg,
                formation_energy_per_atom=fe,
                magnetic_type_id=mag,
                drop_band_gap=drop1,
                drop_formation_energy=drop1,
                drop_magnetic_type=drop1,
            )

            sqrt_ab_t = consts["sqrt_ab"][t].unsqueeze(1)
            sqrt_omab_t = consts["sqrt_one_minus_ab"][t].unsqueeze(1)
            if pred_type == "v":
                eps_cond = sqrt_omab_t * x + sqrt_ab_t * out_cond
                eps_uncond = sqrt_omab_t * x + sqrt_ab_t * out_uncond
            else:
                eps_cond = out_cond
                eps_uncond = out_uncond

            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        beta_t = consts["betas"][t].unsqueeze(1)
        sqrt_recip_alpha_t = consts["sqrt_recip_alpha"][t].unsqueeze(1)
        if ti % 50 == 0:
            eps_norm = float(eps.norm().item())
            eps_std = float(eps.std().item())
            beta_val = float(beta_t[0, 0].item())
            sra = float(sqrt_recip_alpha_t[0, 0].item())
            somab = float(sqrt_omab_t[0, 0].item())
            print(
                f"[sample] t={ti} eps_norm={eps_norm:.6f} eps_std={eps_std:.6f} "
                f"beta={beta_val:.8f} sqrt_recip_alpha={sra:.8f} sqrt_omab={somab:.8f}",
                flush=True,
            )

        model_mean = sqrt_recip_alpha_t * (x - beta_t * eps / sqrt_omab_t)
        if ti % 50 == 0:
            mm_norm = float(model_mean.norm().item())
            mm_std = float(model_mean.std().item())
            print(
                f"[sample] t={ti} model_mean_norm={mm_norm:.6f} model_mean_std={mm_std:.6f}",
                flush=True,
            )

        if ti == 0:
            x = model_mean
        else:
            log_var = consts["posterior_log_var_clipped"][t].unsqueeze(1)
            noise = torch.randn_like(x)
            x = model_mean + torch.exp(0.5 * log_var) * noise

    return x


class LatentProbe(nn.Module):
    """
    简单的 latent→属性 probe，用于评估条件可控性（不用于生成）。
    """

    def __init__(self, latent_dim: int, mag_classes: int):
        super().__init__()
        hid = 512
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.SiLU(),
        )
        self.head_bg = nn.Linear(hid, 1)
        self.head_fe = nn.Linear(hid, 1)
        self.head_mag = nn.Linear(hid, mag_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(x)
        return {
            "bg": self.head_bg(h).squeeze(-1),
            "fe": self.head_fe(h).squeeze(-1),
            "mag_logits": self.head_mag(h),
        }


def train_probe(
    mu: torch.Tensor,
    prop: Dict,
    train_idx: torch.Tensor,
    mag_classes: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> LatentProbe:
    """
    训练一个轻量 probe，用于评估生成结果是否符合条件。

    说明：
        - 这是评估工具，不追求极致精度，只要能反映“引导变强→预测更贴近目标”的趋势即可。
    """
    model = LatentProbe(mu.shape[1], mag_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    bg = prop["band_gap"].to(device).float()
    fe = prop["formation_energy_per_atom"].to(device).float()
    mag = prop["magnetic_type_id"].to(device).long()

    x = mu.to(device).float()
    idx = train_idx.to(device).long()

    n = int(idx.numel())
    for ep in range(1, epochs + 1):
        perm = idx[torch.randperm(n, device=device)]
        model.train()
        total = 0.0
        nb = 0

        for i in range(0, n, batch_size):
            bidx = perm[i : i + batch_size]
            xb = x[bidx]
            out = model(xb)

            loss_bg = F.smooth_l1_loss(out["bg"], bg[bidx])
            loss_fe = F.smooth_l1_loss(out["fe"], fe[bidx])
            loss_mag = F.cross_entropy(out["mag_logits"], mag[bidx])

            loss = loss_bg + loss_fe + loss_mag

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total += float(loss.item())
            nb += 1

        print(f"[probe][ep={ep}] loss={total/max(1,nb):.4f}")

    model.eval()
    return model


@torch.no_grad()
def probe_eval(
    probe: LatentProbe,
    x: torch.Tensor,
    cond: Dict[str, torch.Tensor],
    mag_vocab: List[str],
) -> Dict:
    """
    用 probe 评估生成的 latent 是否遵循条件。
    """
    out = probe(x)
    bg_pred = out["bg"]
    fe_pred = out["fe"]
    mag_pred = out["mag_logits"].argmax(dim=-1)

    bg_t = cond["band_gap"]
    fe_t = cond["formation_energy_per_atom"]
    mag_t = cond["magnetic_type_id"]

    res = {
        "bg_mae": float((bg_pred - bg_t).abs().mean().item()),
        "fe_mae": float((fe_pred - fe_t).abs().mean().item()),
        "mag_acc": float((mag_pred == mag_t).float().mean().item()),
        "mag_pred_count": {},
    }
    for k in mag_pred.tolist():
        name = mag_vocab[int(k)] if 0 <= int(k) < len(mag_vocab) else "unknown"
        res["mag_pred_count"][name] = res["mag_pred_count"].get(name, 0) + 1
    return res


@torch.no_grad()
def decode_and_validate(
    vae_ckpt: Path,
    x0_mu: torch.Tensor,
    data_dir: Path,
    device: torch.device,
    out_dir: Path,
    save_name: str,
    occu_threshold: float,
    postprocess: str,
    min_atom_dist: float,
    too_close_topk: int,
    mask_for_postprocess: torch.Tensor = None,
    do_refine: bool = False,
    refine_steps: int = 100,
    refine_dmin: float = 0.5,
    refine_lr: float = 1e-2,
) -> Dict:
    """
    将生成的 mu 解码回 FTCP，并复用 validate_vae 的后处理/有效性检查统计 validity。

    返回:
        dict: validity 统计与一些中间产物路径
    """
    _add_paths()
    from ftcp_ldm.vae import VAE
    from ftcp_ldm import validate_vae as vv
    from ftcp_ldm.data.build_FTCP_maskF import get_ftcp_layout_meta

    ckpt = torch.load(vae_ckpt, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    H = int(ckpt["H"])
    W = int(ckpt["W"])
    latent_dim = int(ckpt_args.get("latent_dim", x0_mu.shape[1]))
    embedding_dim = int(ckpt_args.get("embedding_dim", 128))

    model = VAE(channel_dim=H, input_dim=W, embedding_dim=embedding_dim, latent_dim=latent_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    norm_params = vv.get_norm_params_from_ckpt(ckpt)

    prop_payload = torch.load(data_dir / "prop.pt", map_location="cpu", weights_only=True)
    ds_payload = torch.load(data_dir / "dataset_F.pt", map_location="cpu", weights_only=True)
    max_elms = int(ds_payload["max_elms"])
    max_sites = int(ds_payload["max_sites"])
    layout = get_ftcp_layout_meta(max_elms=max_elms, max_sites=max_sites)
    elm_str = vv._load_element_list()

    rows = layout["rows"]
    width_real = int(layout["width_real"])
    c0, c1 = 0, width_real
    r_ELM_s, r_ELM_e = rows["ELM"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    r_L_s, r_L_e = rows["LATT"]

    B = x0_mu.shape[0]
    x_hat_logits = model.decode(x0_mu.to(device))
    x_hat_norm = torch.sigmoid(x_hat_logits).float()

    if postprocess != "none":
        if mask_for_postprocess is not None:
            m = mask_for_postprocess.to(device)
            elm_mask = m[:, r_ELM_s:r_ELM_e, c0:c1]
            valid_cols = elm_mask.any(dim=1)

            so_mask = m[:, r_SO_s:r_SO_e, c0:c1]
            valid_rows = so_mask.any(dim=-1)
            valid_cols_so = so_mask.any(dim=1)
        else:
            occu = x_hat_norm[:, r_SO_s:r_SO_e, c0:c1]
            row_max = occu.max(dim=2).values
            row_active = row_max >= float(occu_threshold)
            row_idx = torch.arange(r_SO_e - r_SO_s, device=device).view(1, -1)
            last_row = (row_active * row_idx).max(dim=1).values
            nsites = torch.where(row_active.any(dim=1), last_row + 1, torch.zeros_like(last_row)).long()
            valid_rows = row_idx < nsites.view(-1, 1)

            occu_active = occu * valid_rows.unsqueeze(2).float()
            col_max = occu_active.max(dim=1).values
            col_active = col_max >= float(occu_threshold)
            col_idx = torch.arange(c1 - c0, device=device).view(1, -1)
            last_col = (col_active * col_idx).max(dim=1).values
            nelements = torch.where(col_active.any(dim=1), last_col + 1, torch.zeros_like(last_col)).long()
            valid_cols = col_idx < nelements.view(-1, 1)
            valid_cols_so = valid_cols

        elm_logits = x_hat_logits[:, r_ELM_s:r_ELM_e, c0:c1]
        if postprocess == "prob":
            elm_out = torch.softmax(elm_logits, dim=1)
        else:
            elm_idx = elm_logits.argmax(dim=1, keepdim=True)
            elm_out = torch.zeros_like(elm_logits).scatter_(1, elm_idx, 1.0)
        elm_out = elm_out * valid_cols.unsqueeze(1).float()
        x_hat_norm[:, r_ELM_s:r_ELM_e, c0:c1] = elm_out

        so_logits = x_hat_logits[:, r_SO_s:r_SO_e, c0:c1]
        neg_inf = torch.finfo(so_logits.dtype).min
        so_logits = so_logits.masked_fill(~valid_cols_so.unsqueeze(1), neg_inf)
        if postprocess == "prob":
            so_out = torch.softmax(so_logits, dim=-1)
        else:
            so_idx = so_logits.argmax(dim=-1, keepdim=True)
            so_out = torch.zeros_like(so_logits).scatter_(-1, so_idx, 1.0)
        so_out = so_out * valid_rows.unsqueeze(-1).float()
        x_hat_norm[:, r_SO_s:r_SO_e, c0:c1] = so_out

    x_hat = vv.apply_inverse_normalization(x_hat_norm, layout, norm_params).cpu()

    if do_refine:
        print(f"Refining {B} structures...", flush=True)
        # Extract Coords, Lat
        coords = x_hat[:, r_SC_s:r_SC_e, c0 : c0 + 3].to(device)
        lengths = x_hat[:, r_L_s, c0 : c0 + 3].to(device)
        angles = x_hat[:, r_L_s + 1, c0 : c0 + 3].to(device)
        lat = lattice_from_lengths_angles(lengths, angles)

        # Determine Mask
        if mask_for_postprocess is not None:
            m = mask_for_postprocess.to(device)
            so_mask = m[:, r_SO_s:r_SO_e, c0:c1]
            row_active = so_mask.any(dim=-1)
        else:
            occu_norm = x_hat_norm[:, r_SO_s:r_SO_e, c0:c1].to(device)
            row_max = occu_norm.max(dim=2).values
            row_active = row_max >= float(occu_threshold)

        coords_refined = refine_structure(
            coords,
            lat,
            row_active,
            dmin=refine_dmin,
            steps=refine_steps,
            lr=refine_lr,
            device=device,
        )
        x_hat[:, r_SC_s:r_SC_e, c0 : c0 + 3] = coords_refined.cpu()

    valid_comp = 0
    valid_struct = 0
    total = 0
    n_struct_bad_lattice = 0
    n_struct_exception = 0
    n_struct_build_fail = 0
    n_struct_nonfinite = 0
    n_struct_too_close = 0
    n_struct_small_volume = 0
    total_close_pairs = 0
    max_close_pairs = 0
    close_pair_records = []

    for b in range(B):
        ftcp_rec = x_hat[b]

        ftcp_rec_pp, _ = vv.sanitize_ftcp_by_occupancy(ftcp_rec, layout, occu_threshold=float(occu_threshold))
        pred_struct = vv.ftcp_to_structure_from_postprocess(
            ftcp_rec_pp,
            layout,
            elm_str,
            occu_threshold=float(occu_threshold),
        )

        if pred_struct is None:
            n_struct_build_fail += 1
            total += 1
            continue

        pred_comp, pred_count = vv._smact_inputs_from_structure(pred_struct)
        pred_comp_valid = vv._smact_validity(pred_comp, pred_count)

        pred_struct_valid = False
        if pred_comp_valid:
            lat = torch.as_tensor(np.array(pred_struct.lattice.matrix, copy=True))
            vol = float(pred_struct.lattice.volume)
            if (not torch.isfinite(lat).all().item()) or (not math.isfinite(vol)):
                n_struct_bad_lattice += 1
                n_struct_nonfinite += 1
            elif abs(vol) < 1e-6:
                n_struct_bad_lattice += 1
                n_struct_small_volume += 1
            else:
                try:
                    pred_struct_valid = bool(vv._structure_validity(pred_struct))
                except Exception:
                    n_struct_exception += 1
                    pred_struct_valid = False

                dist_mat = pred_struct.distance_matrix
                dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * 10.5)
                min_dist = float(dist_mat.min())
                if min_dist < float(min_atom_dist):
                    n_struct_too_close += 1
                close_mask = dist_mat < float(min_atom_dist)
                close_pairs = int(np.triu(close_mask, 1).sum())
                if close_pairs > 0:
                    total_close_pairs += close_pairs
                    if close_pairs > max_close_pairs:
                        max_close_pairs = close_pairs
                    min_idx = np.unravel_index(np.argmin(dist_mat), dist_mat.shape)
                    close_pair_records.append(
                        {
                            "idx": int(b),
                            "min_dist": float(min_dist),
                            "min_pair": [int(min_idx[0]), int(min_idx[1])],
                            "close_pairs": int(close_pairs),
                        }
                    )
                if float(vol) < 0.1:
                    n_struct_small_volume += 1

        if pred_comp_valid:
            valid_comp += 1
        if pred_comp_valid and pred_struct_valid:
            valid_struct += 1

        total += 1

    close_pair_records = sorted(
        close_pair_records,
        key=lambda x: (int(x["close_pairs"]), -float(x["min_dist"])),
        reverse=True,
    )
    out = {
        "n": int(total),
        "valid_comp_rate": float(valid_comp / max(1, total)),
        "valid_struct_rate": float(valid_struct / max(1, total)),
        "n_struct_bad_lattice": int(n_struct_bad_lattice),
        "n_struct_exception": int(n_struct_exception),
        "n_struct_build_fail": int(n_struct_build_fail),
        "n_struct_nonfinite": int(n_struct_nonfinite),
        "n_struct_too_close": int(n_struct_too_close),
        "n_struct_small_volume": int(n_struct_small_volume),
        "rate_struct_build_fail": float(n_struct_build_fail / max(1, total)),
        "rate_struct_bad_lattice": float(n_struct_bad_lattice / max(1, total)),
        "total_close_pairs": int(total_close_pairs),
        "mean_close_pairs": float(total_close_pairs / max(1, total)),
        "max_close_pairs": int(max_close_pairs),
        "too_close_topk": close_pair_records[: int(max(0, too_close_topk))],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ftcp": x_hat}, out_dir / str(save_name))
    return out


def main() -> None:
    """
    sample + validation 主入口。
    """
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/data")
    p.add_argument("--diff_ckpt", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/ckpt/select_diff/diff_epoch485_val0.299317.pt")
    p.add_argument("--vae_ckpt", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/ckpt/vae/vae_epoch983_val0.0040.pt")
    p.add_argument("--out_dir", type=str, default="/mnt/data/yangzihan/ftcp_ldm/LDM/eval")

    p.add_argument("--n_samples", type=int, default=2048)
    p.add_argument("--sample_batch_size", type=int, default=256)
    p.add_argument("--guidance_scale", type=float, default=2.0)
    p.add_argument("--guidance_scales", type=str, default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")

    p.add_argument("--occu_threshold", type=float, default=0.9)
    p.add_argument("--postprocess", type=str, default="prob", choices=["none", "prob", "hard"])
    p.add_argument("--min_atom_dist", type=float, default=0.5)
    p.add_argument("--too_close_topk", type=int, default=20)

    p.add_argument("--probe_epochs", type=int, default=5)
    p.add_argument("--probe_batch_size", type=int, default=2048)
    p.add_argument("--run_probe", default=True)
    p.add_argument("--run_decode_validate", default=True)
    p.add_argument("--run_refine", action="store_true", default=True)
    p.add_argument("--no_refine", action="store_false", dest="run_refine")
    p.add_argument("--refine_steps", type=int, default=300)
    p.add_argument("--refine_dmin", type=float, default=0.5)
    p.add_argument("--refine_lr", type=float, default=1e-2)

    p.add_argument("--struct_guidance_scale", type=float, default=2.0)
    p.add_argument("--struct_scales", type=str, default="")
    p.add_argument("--struct_guidance_t_max", type=int, default=300)
    p.add_argument("--struct_guidance_occu_weight", type=float, default=1.0)
    p.add_argument("--struct_guidance_nsites_weight", type=float, default=0.5)
    p.add_argument("--struct_guidance_step_size", type=float, default=5e-2)
    p.add_argument("--struct_guidance_repulse_weight", type=float, default=0.05)
    p.add_argument("--struct_guidance_repulse_dmin", type=float, default=0.5)
    p.add_argument("--struct_guidance_repulse_alpha", type=float, default=30.0)
    p.add_argument("--struct_guidance_row_active_threshold", type=float, default=0.5)
    p.add_argument("--struct_guidance_row_active_k", type=float, default=20.0)
    p.add_argument("--struct_guidance_repulse_use_pred_active", action="store_true")
    p.add_argument("--struct_guidance_pair_weight_eps", type=float, default=0.05)


    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    guidance_scales = parse_scales(args.guidance_scales)
    if not guidance_scales:
        guidance_scales = [float(args.guidance_scale)]
    struct_scales = parse_scales(args.struct_scales)
    if not struct_scales:
        struct_scales = [float(args.struct_guidance_scale)]
    scan_mode = bool(str(args.guidance_scales).strip()) or bool(str(args.struct_scales).strip())

    _add_paths()
    from backbone import DiT1D, DiTConfig

    diff = torch.load(args.diff_ckpt, map_location="cpu", weights_only=True)
    meta = diff.get("meta", {})
    ckpt_args = diff.get("args", {})

    latent_dim = int(meta.get("latent_dim", 256))
    mag_classes = int(meta.get("magnetic_num_classes", 5))
    mag_vocab = list(meta.get("magnetic_vocab", ["unknown"] * mag_classes))

    use_struct_guidance = float(args.struct_guidance_scale) > 0.0
    ds_payload = None
    layout = None
    rows = None
    width_real = 0
    max_sites = 0
    max_elms = 0
    norm_params = None
    vv = None
    if use_struct_guidance:
        from ftcp_ldm import validate_vae as vv
        from ftcp_ldm.data.build_FTCP_maskF import get_ftcp_layout_meta

        ds_payload = torch.load(data_dir / "dataset_F.pt", map_location="cpu", weights_only=True)
        max_elms = int(ds_payload["max_elms"])
        max_sites = int(ds_payload["max_sites"])
        layout = get_ftcp_layout_meta(max_elms=max_elms, max_sites=max_sites)
        rows = layout["rows"]
        width_real = int(layout["width_real"])

        vae_ckpt = torch.load(args.vae_ckpt, map_location="cpu")
        norm_params = vv.get_norm_params_from_ckpt(vae_ckpt)

    model_cfg = DiTConfig(
        latent_dim=latent_dim,
        patch_size=int(ckpt_args.get("patch_size", 16)),
        d_model=int(ckpt_args.get("d_model", 256)),
        n_layers=int(ckpt_args.get("n_layers", 4)),
        n_heads=int(ckpt_args.get("n_heads", 8)),
        magnetic_num_classes=mag_classes,
        struct_head=bool(use_struct_guidance),
        max_sites=int(max_sites),
        width_real=int(width_real),
    )
    print(f"Debug: latent_dim={latent_dim}, width_real={width_real}, max_sites={max_sites}, max_elms={max_elms}", flush=True)

    model = DiT1D(model_cfg).to(device)
    print(f"Debug: Model loaded. Memory: {torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)

    # Disable gradients for model parameters
    for p in model.parameters():
        p.requires_grad_(False)

    state = diff["model_state"]
    if not use_struct_guidance:
        state = {k: v for k, v in state.items() if not k.startswith("struct_")}
    model.load_state_dict(state, strict=True)
    model.eval()

    timesteps = int(ckpt_args.get("timesteps", 1000))
    beta_schedule = str(ckpt_args.get("beta_schedule", "cosine"))
    pred_type = str(ckpt_args.get("pred_type", "eps"))
    consts = make_ddpm_constants(timesteps, device=device, beta_schedule=beta_schedule)

    latent_norm = bool(ckpt_args.get("latent_norm", False))
    latent_mean = meta.get("latent_mean", None)
    latent_std = meta.get("latent_std", None)
    if latent_norm and (latent_mean is not None) and (latent_std is not None):
        latent_mean = latent_mean.to(device).float()
        latent_std = latent_std.to(device).float()
    else:
        latent_mean = None
        latent_std = None

    prop = torch.load(data_dir / "prop.pt", map_location="cpu", weights_only=True)
    split = torch.load(data_dir / "split_idx.pt", map_location="cpu", weights_only=True)
    val_idx = split["val_idx"].long()

    bg = prop["band_gap"].float()
    fe = prop["formation_energy_per_atom"].float()
    mag = prop["magnetic_type_id"].long()

    bg_train = bg[split["train_idx"].long()]
    fe_train = fe[split["train_idx"].long()]
    bg_mean = float(bg_train.mean().item())
    bg_std = float(bg_train.std(unbiased=False).clamp(min=1e-8).item())
    fe_mean = float(fe_train.mean().item())
    fe_std = float(fe_train.std(unbiased=False).clamp(min=1e-8).item())

    pick = val_idx[torch.randperm(val_idx.numel())[: args.n_samples]]
    cond = {
        "band_gap": ((bg[pick] - bg_mean) / bg_std).to(device),
        "formation_energy_per_atom": ((fe[pick] - fe_mean) / fe_std).to(device),
        "magnetic_type_id": mag[pick].to(device),
    }

    ftcp_pick = None
    mask_pick = None
    if use_struct_guidance:
        ftcp_pick = ds_payload["ftcp"].float()[pick.cpu()]
        mask_pick = ds_payload["mask"].bool()[pick.cpu()]

        c0, c1 = 0, width_real
        r_Ls, r_Le = rows["LATT"]
        r_Cs, r_Ce = rows["SITE_COOR"]
        r_Os, r_Oe = rows["SITE_OCCU"]

    if use_struct_guidance:
        for p in model.parameters():
            p.requires_grad_(False)

    probe = None
    if args.run_probe:
        mu_payload = torch.load(data_dir / "mu.pt", map_location="cpu", weights_only=True)
        mu_all = mu_payload["mu"].float()
        train_idx = split["train_idx"].long()

        probe = train_probe(
            mu=mu_all,
            prop={
                "band_gap": ((bg - bg_mean) / bg_std),
                "formation_energy_per_atom": ((fe - fe_mean) / fe_std),
                "magnetic_type_id": mag,
            },
            train_idx=train_idx,
            mag_classes=mag_classes,
            device=device,
            epochs=int(args.probe_epochs),
            batch_size=int(args.probe_batch_size),
        )

    mu_pick = None
    z_pick = None
    mask_pick = None
    if args.run_decode_validate:
        mu_payload = torch.load(data_dir / "mu.pt", map_location="cpu", weights_only=True)
        z_payload = torch.load(data_dir / "z.pt", map_location="cpu", weights_only=True)
        mu_pick = mu_payload["mu"].float()[pick.cpu()]
        z_pick = z_payload["z"].float()[pick.cpu()]

        if ds_payload is None:
            ds_payload = torch.load(data_dir / "dataset_F.pt", map_location="cpu", weights_only=True)
        mask_pick = ds_payload["mask"].bool()[pick.cpu()]

    for g in guidance_scales:
        for s in struct_scales:
            if scan_mode:
                out_dir_i = out_dir / f"A_{fmt_scale(g)}_S_{fmt_scale(s)}"
            else:
                out_dir_i = out_dir
            out_dir_i.mkdir(parents=True, exist_ok=True)

            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

            bs = int(args.sample_batch_size)
            if bs <= 0:
                bs = int(args.n_samples)

            x0_chunks = []
            print(f"Start sampling {args.n_samples} samples...", flush=True)
            print(f"Debug: Pre-sample Memory: {torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)
            for s_idx in range(0, int(args.n_samples), bs):
                e = min(int(args.n_samples), s_idx + bs)
                print(f"Sampling batch {s_idx}-{e}...", flush=True)
                cond_s = {
                    "band_gap": cond["band_gap"][s_idx:e],
                    "formation_energy_per_atom": cond["formation_energy_per_atom"][s_idx:e],
                    "magnetic_type_id": cond["magnetic_type_id"][s_idx:e],
                }
                struct_s = None
                if use_struct_guidance:
                    ftcp_s = ftcp_pick[s_idx:e].to(device)
                    mask_s = mask_pick[s_idx:e].to(device)
                    with torch.no_grad():
                        x_gt_norm = vv.apply_forward_normalization(ftcp_s, mask_s, layout, norm_params)

                    struct_s = {
                        "occu_gt": x_gt_norm[:, r_Os:r_Oe, c0:c1],
                        "occu_mask": mask_s[:, r_Os:r_Oe, c0:c1],
                        "coord_mask": mask_s[:, r_Cs:r_Ce, c0 : c0 + 3],
                        "length_min": norm_params["length_min"].to(device).float(),
                        "length_max": norm_params["length_max"].to(device).float(),
                        "angle_scale": float(norm_params.get("angle_scale", 180.0)),
                    }

                x0_s = ddpm_sample(
                    model=model,
                    consts=consts,
                    shape=(e - s_idx, latent_dim),
                    cond=cond_s,
                    guidance_scale=float(g),
                    pred_type=pred_type,
                    struct_cond=struct_s,
                    struct_guidance_scale=float(s),
                    struct_t_max=int(args.struct_guidance_t_max),
                    struct_guidance_occu_weight=float(args.struct_guidance_occu_weight),
                    struct_guidance_nsites_weight=float(args.struct_guidance_nsites_weight),
                    struct_guidance_step_size=float(args.struct_guidance_step_size),
                    struct_guidance_repulse_weight=float(args.struct_guidance_repulse_weight),
                    struct_guidance_repulse_dmin=float(args.struct_guidance_repulse_dmin),
                    struct_guidance_repulse_alpha=float(args.struct_guidance_repulse_alpha),
                    struct_guidance_row_active_threshold=float(args.struct_guidance_row_active_threshold),
                    struct_guidance_row_active_k=float(args.struct_guidance_row_active_k),
                    struct_guidance_repulse_use_pred_active=bool(args.struct_guidance_repulse_use_pred_active),
                    struct_guidance_pair_weight_eps=float(args.struct_guidance_pair_weight_eps),
                )
                x0_chunks.append(x0_s)

            print("Sampling finished. Concatenating...", flush=True)
            x0 = torch.cat(x0_chunks, dim=0).detach()

            if latent_mean is not None:
                x0_out = x0 * latent_std + latent_mean
            else:
                x0_out = x0

            torch.save(
                {
                    "mu": x0_out.cpu(),
                    "pick_idx": pick.cpu(),
                    "guidance_scale": float(g),
                    "struct_guidance_scale": float(s),
                    "beta_schedule": beta_schedule,
                    "pred_type": pred_type,
                    "latent_norm": bool(latent_mean is not None),
                },
                out_dir_i / "gen_mu.pt",
            )

            results = {
                "n_samples": int(args.n_samples),
                "guidance_scale": float(g),
                "struct_guidance_scale": float(s),
                "diff_ckpt": str(args.diff_ckpt),
                "beta_schedule": beta_schedule,
                "pred_type": pred_type,
                "latent_norm": bool(latent_mean is not None),
            }

            if args.run_probe and probe is not None:
                pr = probe_eval(probe, x0_out, cond, mag_vocab=mag_vocab)
                results["probe"] = pr

            if args.run_decode_validate:
                dv_gen = decode_and_validate(
                    vae_ckpt=Path(args.vae_ckpt),
                    x0_mu=x0_out,
                    data_dir=data_dir,
                    device=device,
                    out_dir=out_dir_i,
                    save_name="gen_ftcp.pt",
                    occu_threshold=float(args.occu_threshold),
                    postprocess=str(args.postprocess),
                    min_atom_dist=float(args.min_atom_dist),
                    too_close_topk=int(args.too_close_topk),
                    mask_for_postprocess=None,
                    do_refine=bool(args.run_refine),
                    refine_steps=int(args.refine_steps),
                    refine_dmin=float(args.refine_dmin),
                    refine_lr=float(args.refine_lr),
                )

                dv_gt_mu = decode_and_validate(
                    vae_ckpt=Path(args.vae_ckpt),
                    x0_mu=mu_pick,
                    data_dir=data_dir,
                    device=device,
                    out_dir=out_dir_i,
                    save_name="gt_mu_ftcp.pt",
                    occu_threshold=float(args.occu_threshold),
                    postprocess=str(args.postprocess),
                    min_atom_dist=float(args.min_atom_dist),
                    too_close_topk=int(args.too_close_topk),
                    mask_for_postprocess=mask_pick,
                    do_refine=False,
                )
                dv_gt_z = decode_and_validate(
                    vae_ckpt=Path(args.vae_ckpt),
                    x0_mu=z_pick,
                    data_dir=data_dir,
                    device=device,
                    out_dir=out_dir_i,
                    save_name="gt_z_ftcp.pt",
                    occu_threshold=float(args.occu_threshold),
                    postprocess=str(args.postprocess),
                    min_atom_dist=float(args.min_atom_dist),
                    too_close_topk=int(args.too_close_topk),
                    mask_for_postprocess=mask_pick,
                    do_refine=False,
                )

                results["decode_validate"] = {
                    "gen": dv_gen,
                    "gt_mu": dv_gt_mu,
                    "gt_z": dv_gt_z,
                }

            with open(out_dir_i / "metrics.json", "w") as f:
                json.dump(results, f, indent=2)

            print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()