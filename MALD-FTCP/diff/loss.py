import math
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(min=1e-8, max=0.999)


def make_ddpm_constants(timesteps: int, device: torch.device, beta_schedule: str) -> Dict[str, torch.Tensor]:
    if beta_schedule == "cosine":
        betas = cosine_beta_schedule(timesteps)
    elif beta_schedule == "linear":
        betas = linear_beta_schedule(timesteps)
    else:
        raise ValueError("beta_schedule must be 'linear' or 'cosine'")

    betas = betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-20)

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "snr": snr,
    }


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, consts: Dict[str, torch.Tensor]) -> torch.Tensor:
    sqrt_ab = consts["sqrt_alphas_cumprod"][t].unsqueeze(1)
    sqrt_omab = consts["sqrt_one_minus_alphas_cumprod"][t].unsqueeze(1)
    return sqrt_ab * x0 + sqrt_omab * noise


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


def compute_diffusion_loss(
    pred: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    consts: Dict[str, torch.Tensor],
    pred_type: str,
    p2_gamma: float,
    p2_k: float,
):
    sqrt_ab = consts["sqrt_alphas_cumprod"][t].unsqueeze(1)
    sqrt_omab = consts["sqrt_one_minus_alphas_cumprod"][t].unsqueeze(1)

    if pred_type == "eps":
        target = noise
    else:
        target = sqrt_ab * noise - sqrt_omab * x0

    mse_per = (pred - target).pow(2).mean(dim=1)
    mse_unweighted = mse_per.mean()
    snr = consts["snr"][t]
    w = (float(p2_k) + snr).pow(-float(p2_gamma))
    loss = (w * mse_per).mean()
    return loss, mse_unweighted, w, snr


def compute_struct_aux_loss(
    struct_pred: Dict[str, torch.Tensor],
    ftcp_gt: torch.Tensor,
    mask_gt: torch.Tensor,
    vv: Any,
    layout: Dict,
    norm_params: Dict,
    rows: Dict,
    width_real: int,
    args: Any,
    weights: Dict[str, float] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    x_gt_norm = vv.apply_forward_normalization(ftcp_gt, mask_gt, layout, norm_params)
    x_gt_norm = x_gt_norm.float()

    if weights is None:
        weights = {
            "occu": float(args.struct_occu_weight),
            "nsites": float(getattr(args, "struct_nsites_weight", 0.0)),
            "repulse": float(getattr(args, "struct_repulse_weight", 0.0)),
            "coord": float(getattr(args, "struct_coord_weight", 1.0)),
            "latt": float(getattr(args, "struct_latt_weight", 1.0)),
        }

    c0, c1 = 0, int(width_real)
    r_Ls, r_Le = rows["LATT"]
    r_Cs, r_Ce = rows["SITE_COOR"]
    r_Os, r_Oe = rows["SITE_OCCU"]

    coord_mask = mask_gt[:, r_Cs:r_Ce, c0 : c0 + 3]

    occu_logits = struct_pred["occu_logits"].float()
    occu_logits = torch.nan_to_num(occu_logits, nan=0.0, posinf=0.0, neginf=0.0)
    occu_gt = x_gt_norm[:, r_Os:r_Oe, c0:c1]
    occu_mask = mask_gt[:, r_Os:r_Oe, c0:c1]
    valid_rows = occu_mask.any(dim=-1)
    active_gt = occu_gt.max(dim=-1).values > 0.5
    if bool(valid_rows.any().item()):
        valid_cols = occu_mask.any(dim=1)
        valid_cols_any = valid_cols.any(dim=1)
        neg_inf = torch.finfo(occu_logits.dtype).min
        occu_logits_ce = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)
        if bool((~valid_cols_any).any().item()):
            occu_logits_ce = occu_logits_ce.clone()
            occu_logits_ce[~valid_cols_any] = 0.0
        occu_logits_ce = occu_logits_ce.reshape(-1, occu_logits_ce.shape[-1])
        occu_target = occu_gt.argmax(dim=-1).reshape(-1)
        ce = F.cross_entropy(occu_logits_ce, occu_target, reduction="none").view(occu_gt.shape[0], -1)
        if bool(active_gt.any().item()):
            aux_occu = ce[active_gt].mean()
        else:
            aux_occu = torch.tensor(0.0, device=ftcp_gt.device)
    else:
        aux_occu = torch.tensor(0.0, device=ftcp_gt.device)

    nsites_loss = torch.tensor(0.0, device=ftcp_gt.device)
    if float(getattr(args, "struct_nsites_weight", 0.0)) > 0 and bool(valid_rows.any().item()):
        valid_cols = occu_mask.any(dim=1)
        valid_cols_any = valid_cols.any(dim=1)
        neg_inf = torch.finfo(occu_logits.dtype).min
        so_logits = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)
        if bool((~valid_cols_any).any().item()):
            so_logits = so_logits.clone()
            so_logits[~valid_cols_any] = 0.0
        so_prob = torch.softmax(so_logits, dim=-1)
        so_prob = torch.nan_to_num(so_prob, nan=0.0, posinf=0.0, neginf=0.0)
        row_max = so_prob.max(dim=-1).values

        thr = float(args.struct_row_active_threshold)
        kappa = float(args.struct_row_active_k)
        row_p = torch.sigmoid(kappa * (row_max - thr))
        row_p = torch.nan_to_num(row_p, nan=0.0, posinf=1.0, neginf=0.0)

        # 只在 layout-valid 的行上监督
        target = active_gt.float()
        mask = valid_rows.float()
        eps = 1e-6
        row_p = row_p.clamp(min=eps, max=1.0 - eps)
        bce = -(target * torch.log(row_p) + (1 - target) * torch.log(1 - row_p))
        nsites_loss = (bce * mask).sum() / mask.sum().clamp(min=1.0)

    repulse_loss = torch.tensor(0.0, device=ftcp_gt.device)
    if weights.get("repulse", 0.0) > 0:
        latt_hat = struct_pred["latt"]
        coord_hat = struct_pred["coord"]

        # Build a physical-scale structure from predicted latt/coord (others from GT norm)
        x_hat_norm = x_gt_norm.clone()
        x_hat_norm[:, r_Ls:r_Le, c0 : c0 + 3] = latt_hat
        x_hat_norm[:, r_Cs:r_Ce, c0 : c0 + 3] = coord_hat
        x_hat_phys = vv.apply_inverse_normalization(x_hat_norm, layout, norm_params)

        coords = x_hat_phys[:, r_Cs:r_Ce, c0 : c0 + 3]
        lengths = x_hat_phys[:, r_Ls, c0 : c0 + 3]
        angles = x_hat_phys[:, r_Ls + 1, c0 : c0 + 3]
        lat = lattice_from_lengths_angles(lengths, angles)
        coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        lat = torch.nan_to_num(lat, nan=0.0, posinf=0.0, neginf=0.0)

        site_valid = coord_mask.any(dim=-1)  # (B, N)
        valid_struct = torch.isfinite(coords).all(dim=(1, 2)) & torch.isfinite(lat).all(dim=(1, 2))
        if bool((~valid_struct).any().item()):
            coords = coords.clone()
            lat = lat.clone()
            coords[~valid_struct] = 0.0
            lat[~valid_struct] = 0.0
            site_valid = site_valid & valid_struct.unsqueeze(1)

        # Optional subsampling to control O(N^2)
        max_k = int(getattr(args, "struct_repulse_max_sites", 0))
        perm = None
        if max_k > 0 and coords.shape[1] > max_k:
            perm = torch.randperm(coords.shape[1], device=ftcp_gt.device)[:max_k]
            coords = coords[:, perm]
            site_valid = site_valid[:, perm]

        # Compute row_p (soft active probability) if enabled
        row_p = None
        if getattr(args, "struct_repulse_use_pred_active", False):
            valid_cols = occu_mask.any(dim=1)  # (B, W)
            valid_cols_any = valid_cols.any(dim=1)
            neg_inf = torch.finfo(occu_logits.dtype).min
            so_logits = occu_logits.masked_fill(~valid_cols.unsqueeze(1), neg_inf)  # (B, N, W)
            if bool((~valid_cols_any).any().item()):
                so_logits = so_logits.clone()
                so_logits[~valid_cols_any] = 0.0
            so_prob = torch.softmax(so_logits, dim=-1)
            so_prob = torch.nan_to_num(so_prob, nan=0.0, posinf=0.0, neginf=0.0)
            row_max = so_prob.max(dim=-1).values

            thr = float(args.struct_row_active_threshold)
            kappa = float(args.struct_row_active_k)
            row_p = torch.sigmoid(kappa * (row_max - thr))
            row_p = torch.nan_to_num(row_p, nan=0.0, posinf=1.0, neginf=0.0)

            if perm is not None:
                row_p = row_p[:, perm]

        # Pairwise PBC distances
        delta = coords[:, :, None, :] - coords[:, None, :, :]  # (B, N, N, 3)
        delta = (delta + 0.5) % 1.0 - 0.5
        cart = torch.einsum("bijc,bcd->bijd", delta, lat)       # (B, N, N, 3)
        dist_mat = torch.linalg.vector_norm(cart, dim=-1)       # (B, N, N)

        # Safety: avoid NaN/Inf propagation
        dist_mat = torch.nan_to_num(dist_mat, nan=1e6, posinf=1e6, neginf=1e6)

        # mask self distance
        eye = torch.eye(dist_mat.shape[1], device=ftcp_gt.device, dtype=torch.bool).unsqueeze(0)
        dist_mat = dist_mat.masked_fill(eye, 1e6)

        # upper triangle only
        triu = torch.triu(torch.ones_like(dist_mat, dtype=torch.bool), diagonal=1)

        # Soft pair weights
        site_valid_f = site_valid.float()
        pair_w = site_valid_f[:, :, None] * site_valid_f[:, None, :]  # (B, N, N)
        if row_p is not None:
            pair_w = pair_w * (row_p[:, :, None] * row_p[:, None, :])

        # Only consider pairs with enough weight
        eps_w = float(getattr(args, "struct_repulse_pair_weight_eps", 0.05))
        pair_mask = (pair_w > eps_w) & triu  # (B, N, N)

        # --- Repulse Loss (Updated): Penalize ALL violations ---
        dmin = float(args.struct_repulse_dmin)
        alpha = float(args.struct_repulse_alpha)

        # Calculate violation for all pairs: softplus(alpha * (dmin - dist))
        # If dist < dmin, violation is positive.
        x = (dmin - dist_mat) * alpha
        # Clamp x to avoid overflow in softplus/exp
        x = x.clamp(max=50.0)
        viol = F.softplus(x)

        # Weighted squared penalty
        # pair_w: (B, N, N), soft weights based on site validity/activity
        penalty = (viol ** 2) * pair_w

        # Apply mask: only upper triangle and valid pairs are considered
        # Note: dist_mat has 1e6 for self-loops, so viol will be 0 there.
        # We enforce triu to be safe.
        penalty = penalty.masked_fill(~triu, 0.0)

        # Normalize per sample: divide by sum of pair weights (approx number of pairs)
        # This keeps loss magnitude independent of system size.
        denom = pair_w.masked_fill(~triu, 0.0).sum(dim=(1, 2)).clamp(min=1.0)
        repulse_loss = (penalty.sum(dim=(1, 2)) / denom).mean()

        # --- Volume Penalty: Prevent bad lattice (collapsed volume) ---
        # lat: (B, 3, 3)
        vol = torch.det(lat).abs()
        # Minimum volume threshold (Angstrom^3)
        vol_min = 20.0
        vol_viol = F.relu(vol_min - vol)
        # Use squared penalty for strong gradient when violated
        vol_loss = (vol_viol ** 2).mean()

        # Combine into repulse_loss for logging (so we don't need to change print signatures)
        # Scaling factor can be added if needed, but direct addition should work given magnitudes.
        repulse_loss = repulse_loss + vol_loss

    # --- Coord & Latt Loss ---
    coord_loss = torch.tensor(0.0, device=ftcp_gt.device)
    latt_loss = torch.tensor(0.0, device=ftcp_gt.device)

    if weights.get("coord", 0.0) > 0 or weights.get("latt", 0.0) > 0:
        latt_hat = struct_pred["latt"]
        coord_hat = struct_pred["coord"]
        
        # GT Extraction from normalized FTCP
        latt_gt = x_gt_norm[:, r_Ls:r_Le, c0 : c0 + 3]
        coord_gt = x_gt_norm[:, r_Cs:r_Ce, c0 : c0 + 3]

        if weights.get("latt", 0.0) > 0:
            latt_loss = F.mse_loss(latt_hat, latt_gt)

        if weights.get("coord", 0.0) > 0:
            # Masked MSE for coordinates
            diff = (coord_hat - coord_gt) ** 2
            masked_diff = diff * coord_mask.float()
            denom = coord_mask.float().sum().clamp(min=1.0)
            coord_loss = masked_diff.sum() / denom

    aux_loss = (
        weights.get("occu", 0.0) * aux_occu
        + weights.get("nsites", 0.0) * nsites_loss
        + weights.get("repulse", 0.0) * repulse_loss
        + weights.get("coord", 0.0) * coord_loss
        + weights.get("latt", 0.0) * latt_loss
    )
    aux_loss = torch.nan_to_num(aux_loss, nan=0.0, posinf=0.0, neginf=0.0)
    aux_items = {
        "occu": torch.nan_to_num(aux_occu, nan=0.0, posinf=0.0, neginf=0.0),
        "nsites": torch.nan_to_num(nsites_loss, nan=0.0, posinf=0.0, neginf=0.0),
        "repulse": torch.nan_to_num(repulse_loss, nan=0.0, posinf=0.0, neginf=0.0),
        "coord": torch.nan_to_num(coord_loss, nan=0.0, posinf=0.0, neginf=0.0),
        "latt": torch.nan_to_num(latt_loss, nan=0.0, posinf=0.0, neginf=0.0),
    }
    return aux_loss, aux_items