import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import itertools
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import joblib

import smact
from smact.screening import pauling_test

from pymatgen.core.lattice import Lattice
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from ftcp_ldm.vae import VAE
from ftcp_ldm.data.build_FTCP_maskF import get_ftcp_layout_meta
from ftcp_ldm.data.ftcp import _default_data_path


def parse_args() -> argparse.Namespace:
    """
    解析验证脚本的命令行参数。
    """
    parser = argparse.ArgumentParser(description="FTCP VAE 验证与可视化")

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/dataset_F.pt",
        help="构建好的 FTCP 数据集 .pt 路径",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/mnt/data/yangzihan/ftcp_ldm/LDM/ckpt/vae/vae_epoch983_val0.0040.pt",
        help="VAE 训练得到的 checkpoint 路径（.pt）",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/mnt/data/yangzihan/ftcp_ldm/LDM/eval/vae",
        help="输出图片和指标的目录",
    )
    parser.add_argument(
        "--num_val",
        type=int,
        default=512,
        help="用于统计验证误差的样本数量（从验证集中抽取）",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=-1,
        help="用于可视化的样本索引（在验证集索引空间中），-1 表示随机抽取",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="验证时前向计算的 batch size",
    )
    parser.add_argument(
        "--mask_mode",
        type=str,
        default="occupancy",
        choices=["dataset", "occupancy"],
        help="评估时使用的 mask：dataset 使用数据集自带 mask；occupancy 根据 SITE_OCCU 推导结构有效位（用于跨数据集/跨 mask 设计的可比评估）",
    )
    parser.add_argument(
        "--occu_threshold",
        type=float,
        default=0.5,
        help="mask_mode=occupancy 时，判定占位为有效的阈值",
    )
    parser.add_argument(
        "--postprocess",
        type=str,
        default="hard",
        choices=["none", "prob", "hard"],
        help="评估前对离散块做后处理：none=不处理；prob=softmax 概率；hard=argmax one-hot",
    )
    parser.add_argument(
        "--num_gen",
        type=int,
        default=512,
        help="从标准正态采样并 decode 的样本数（<=0 则跳过生成有效性评估）",
    )
    parser.add_argument(
        "--gen_batch_size",
        type=int,
        default=64,
        help="生成有效性评估的 batch size",
    )
    parser.add_argument(
        "--gen_seed",
        type=int,
        default=42,
        help="生成评估的随机种子",
    )

    return parser.parse_args()


def load_dataset(dataset_path: Path) -> Dict[str, torch.Tensor]:
    """
    加载由 build.py 生成的 dataset.pt。

    返回包含:
        ftcp:       (N, H, W)
        mask:       (N, H, W)
        nsites:     (N,)
        material_id: list[str]
        max_elms, max_sites: int
    """
    payload = torch.load(dataset_path, map_location="cpu", weights_only=True)
    return payload


def build_val_indices(
    n_samples: int,
    val_ratio: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据 train_vae.py 中相同的策略构造 train / val 索引集合。

    使用 fixed seed 的随机打乱，保证与训练时的划分方式一致。
    """
    n_val = int(n_samples * val_ratio)
    n_train = n_samples - n_val

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_samples, generator=g).numpy()

    train_indices = perm[:n_train]
    val_indices = perm[n_train:]
    return train_indices, val_indices


def get_norm_params_from_ckpt(ckpt: Dict) -> Dict[str, torch.Tensor]:
    """
    从 checkpoint 中提取归一化参数。

    返回的字典可能包含:
        length_min: (3,)
        length_max: (3,)
        F_min: ()
        F_max: ()
        angle_scale: float

    如果某些键不存在，则不在字典中返回（调用处需要给默认值）。
    """
    params = {}
    if "length_min" in ckpt and "length_max" in ckpt:
        params["length_min"] = ckpt["length_min"].float()
        params["length_max"] = ckpt["length_max"].float()
    if "F_min" in ckpt and "F_max" in ckpt:
        params["F_min"] = ckpt["F_min"].float()
        params["F_max"] = ckpt["F_max"].float()
    if "angle_scale" in ckpt:
        params["angle_scale"] = float(ckpt["angle_scale"])
    else:
        params["angle_scale"] = 180.0
    return params


def apply_forward_normalization(
    x_orig: torch.Tensor,
    mask: torch.Tensor,
    layout: Dict,
    norm_params: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """在验证阶段对原始 FTCP 做与训练阶段一致的归一化。

    仅对 lattice angles / lengths / F_hkl 做归一化，其余块保持原始尺度。
    """
    x = x_orig.clone()
    rows = layout["rows"]
    width_real = layout["width_real"]

    c0, c1 = 0, width_real
    c2, c3 = width_real, x.shape[2]

    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    len_row = r_LATT_s
    ang_row = r_LATT_s + 1

    # 角度: 除以 angle_scale
    angle_scale = norm_params.get("angle_scale", 180.0)
    x[:, ang_row, c0 : c0 + 3] = x[:, ang_row, c0 : c0 + 3] / angle_scale

    # 长度: 按列 MinMax
    length_min = norm_params["length_min"].to(x.device)  # (3,)
    length_max = norm_params["length_max"].to(x.device)
    denom_len = (length_max - length_min).clamp(min=1e-8)
    x[:, len_row, c0 : c0 + 3] = (
        x[:, len_row, c0 : c0 + 3] - length_min.view(1, 3)
    ) / denom_len.view(1, 3)

    # F_hkl: sign*log1p + MinMax
    F_rows_s, F_rows_e = r_EP_s, r_EP_e
    F_block = x[:, F_rows_s:F_rows_e, c2:c3]
    F_mask = mask[:, F_rows_s:F_rows_e, c2:c3]

    F_sign = torch.sign(F_block)
    F_mag = torch.log1p(F_block.abs())
    F_trans = F_sign * F_mag

    F_min = norm_params["F_min"].to(x.device)
    F_max = norm_params["F_max"].to(x.device)
    denom_F = (F_max - F_min).clamp(min=1e-8)

    F_norm = (F_trans - F_min) / denom_F
    F_norm = torch.where(F_mask, F_norm, torch.zeros_like(F_norm))
    x[:, F_rows_s:F_rows_e, c2:c3] = F_norm

    return x


def apply_inverse_normalization(
    x_norm: torch.Tensor,
    layout: Dict,
    norm_params: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """将归一化后的 FTCP 恢复到原始物理尺度。

    与 apply_forward_normalization 互为逆变换（在可逆的近似范围内）。
    """
    x = x_norm.clone()
    rows = layout["rows"]
    width_real = layout["width_real"]

    c0, c1 = 0, width_real
    c2, c3 = width_real, x.shape[2]

    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    len_row = r_LATT_s
    ang_row = r_LATT_s + 1

    angle_scale = norm_params.get("angle_scale", 180.0)
    length_min = norm_params["length_min"].to(x.device)
    length_max = norm_params["length_max"].to(x.device)
    denom_len = (length_max - length_min).clamp(min=1e-8)

    # 长度: 逆 MinMax
    x[:, len_row, c0 : c0 + 3] = (
        x[:, len_row, c0 : c0 + 3] * denom_len.view(1, 3)
    ) + length_min.view(1, 3)

    # 角度: 乘以 angle_scale
    x[:, ang_row, c0 : c0 + 3] = x[:, ang_row, c0 : c0 + 3] * angle_scale

    # F_hkl: 先逆 MinMax，再逆 log1p
    F_rows_s, F_rows_e = r_EP_s, r_EP_e
    F_block = x[:, F_rows_s:F_rows_e, c2:c3]

    F_min = norm_params["F_min"].to(x.device)
    F_max = norm_params["F_max"].to(x.device)
    denom_F = (F_max - F_min).clamp(min=1e-8)

    F_trans = F_block * denom_F + F_min
    F_sign = torch.sign(F_trans)
    F_mag = torch.expm1(F_trans.abs())
    F_orig = F_sign * F_mag

    x[:, F_rows_s:F_rows_e, c2:c3] = F_orig

    return x


def plot_ftcp_single(
    ftcp_mat: np.ndarray,
    mask: np.ndarray,
    layout: Dict,
    title: str,
    ax: plt.Axes,
) -> None:
    """
    在给定的 matplotlib Axes 上绘制一张 FTCP 彩色分块图，
    模仿 build.py 中 sample_and_plot_ftcp 的策略。
    """
    H, W = ftcp_mat.shape
    rows = layout["rows"]
    width_real = layout["width_real"]

    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    r_ELM_s, r_ELM_e = rows["ELM"]
    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_ZERO_s, r_ZERO_e = rows["ZERO_ROW"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    labels = np.zeros((H, W), dtype=int)
    labels[r_ELM_s:r_ELM_e, c0:c1] = 1
    labels[r_LATT_s:r_LATT_e, c0:c1] = 2
    labels[r_SC_s:r_SC_e, c0:c1] = 3
    labels[r_SO_s:r_SO_e, c0:c1] = 4
    labels[r_ZERO_s:r_ZERO_e, c0:c1] = 5
    labels[r_EP_s:r_EP_e, c0:c1] = 6

    r_g = r_SO_e
    r_F_s = r_EP_s
    r_F_e = r_EP_e
    labels[r_g, c2:c3] = 7
    labels[r_F_s:r_F_e, c2:c3] = 8

    cmap = plt.cm.get_cmap("tab10").copy()
    # 自定义颜色与 build.py 基本一致
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(
        [
            "#ffffff",
            "#b3e6b3",
            "#ffe699",
            "#cce5ff",
            "#99ccff",
            "#dddddd",
            "#ffcc99",
            "#ff9999",
            "#cc0000",
        ]
    )

    ax.imshow(labels, aspect="auto", interpolation="nearest", cmap=cmap)

    mask_invalid = ~mask
    ax.imshow(mask_invalid, cmap="Greys", alpha=0.6, interpolation="nearest")

    for r in [r_ELM_e, r_LATT_e, r_SC_e, r_SO_e, r_ZERO_e, r_EP_s]:
        ax.axhline(y=r - 0.5, color="black", linewidth=0.5)
    ax.axvline(x=width_real - 0.5, color="black", linewidth=1)

    for i in range(H):
        for j in range(W):
            val = ftcp_mat[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=4,
                color="black",
            )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Feature dim (real | reciprocal)")
    ax.set_ylabel("Row index")


def plot_reconstruction_pair(
    ftcp_gt: torch.Tensor,
    ftcp_rec: torch.Tensor,
    mask: torch.Tensor,
    layout: Dict,
    png_path: Path,
) -> None:
    """
    绘制 GT 与重构 FTCP 的并排对比图，保存为 PNG。

    说明：
    - 数据集里的 mask 已经包含 F_hkl 的有效位规则（由 Property 决定），
      重构图这里直接按 mask 把无效位置归零，保证可视化与 mask 同步。
    """
    mask = mask.to(dtype=torch.bool, device=ftcp_gt.device)
    ftcp_gt_vis = torch.where(mask, ftcp_gt, torch.zeros_like(ftcp_gt))
    ftcp_rec_vis = torch.where(mask, ftcp_rec, torch.zeros_like(ftcp_rec))

    ftcp_gt_np = ftcp_gt_vis.cpu().numpy()
    ftcp_rec_np = ftcp_rec_vis.cpu().numpy()
    mask_np = mask.cpu().numpy().astype(bool)

    H, W = ftcp_gt_np.shape
    fig_w = max(15, W * 0.3)
    fig_h = max(12, H * 0.25)
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), sharey=True)

    plot_ftcp_single(ftcp_gt_np, mask_np, layout, "Ground Truth FTCP", axes[0])
    plot_ftcp_single(ftcp_rec_np, mask_np, layout, "Reconstructed FTCP", axes[1])

    plt.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def compute_block_metrics(
    ftcp_gt: torch.Tensor,
    ftcp_rec: torch.Tensor,
    mask: torch.Tensor,
    layout: Dict,
) -> Dict[str, float]:
    """
    对某一个样本在不同 FTCP 模块上计算误差指标。

    返回的键包括:
        mae_all
        mae_element
        mae_latt_length
        mae_latt_angle
        rmse_site_coord
        mae_site_occu
        mae_elem_prop
        mae_g
        mae_F
        mae_F_log
    """
    diff = (ftcp_rec - ftcp_gt).abs()
    rows = layout["rows"]
    width_real = layout["width_real"]
    H, W = ftcp_gt.shape

    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    r_ELM_s, r_ELM_e = rows["ELM"]
    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_ZERO_s, r_ZERO_e = rows["ZERO_ROW"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    def mae_block(r0, r1, c0_, c1_, use_mask=True) -> float:
        block_diff = diff[r0:r1, c0_:c1_]
        if use_mask:
            block_mask = mask[r0:r1, c0_:c1_]
            valid = block_mask.sum()
            if valid == 0:
                return 0.0
            return float(block_diff[block_mask].mean().item())
        else:
            return float(block_diff.mean().item())

    def rmse_block(r0, r1, c0_, c1_, use_mask=True) -> float:
        block_diff = diff[r0:r1, c0_:c1_]
        if use_mask:
            block_mask = mask[r0:r1, c0_:c1_]
            valid = block_mask.sum()
            if valid == 0:
                return 0.0
            return float((block_diff[block_mask].pow(2).mean()).sqrt().item())
        else:
            return float((block_diff.pow(2).mean()).sqrt().item())

    # 全局（只在 mask 有效位置上）
    if mask.sum() > 0:
        mae_all = float((diff[mask]).mean().item())
    else:
        mae_all = 0.0

    # 元素矩阵
    mae_element = mae_block(r_ELM_s, r_ELM_e, c0, c1, use_mask=True)

    # 晶格长度 (a,b,c) 与角度 (alpha,beta,gamma)
    # 长度: LATT 第一行的前三列
    len_row = r_LATT_s
    ang_row = r_LATT_s + 1
    mae_latt_length = mae_block(len_row, len_row + 1, c0, c0 + 3, use_mask=True)
    mae_latt_angle = mae_block(ang_row, ang_row + 1, c0, c0 + 3, use_mask=True)

    # 原子坐标: SITE_COOR 前 3 列
    rmse_site_coord = rmse_block(r_SC_s, r_SC_e, c0, c0 + 3, use_mask=True)

    # 占位矩阵: SITE_OCCU 0:width_real
    mae_site_occu = mae_block(r_SO_s, r_SO_e, c0, c1, use_mask=True)

    # 元素属性矩阵
    mae_elem_prop = mae_block(r_EP_s, r_EP_e, c0, c1, use_mask=True)

    # reciprocal 部分: g 行
    r_g = r_SO_e
    mae_g = mae_block(r_g, r_g + 1, c2, c3, use_mask=True)

    # F_hkl: 仅在 GT 的非零位置评估，避免大量 0（padding/无效行）稀释误差
    F_gt = ftcp_gt[r_EP_s:r_EP_e, c2:c3]
    F_rec = ftcp_rec[r_EP_s:r_EP_e, c2:c3]
    F_nz = F_gt.abs() > 1e-6
    if F_nz.any():
        mae_F_nonzero = float((F_rec - F_gt).abs()[F_nz].mean().item())
    else:
        mae_F_nonzero = 0.0

    return {
        "mae_all": mae_all,
        "mae_element": mae_element,
        "mae_latt_length": mae_latt_length,
        "mae_latt_angle": mae_latt_angle,
        "rmse_site_coord": rmse_site_coord,
        "mae_site_occu": mae_site_occu,
        "mae_elem_prop": mae_elem_prop,
        "mae_g": mae_g,
        "mae_F_nonzero": mae_F_nonzero,
    }


def build_mask_from_occupancy(
    ftcp: torch.Tensor,
    layout: Dict,
    occu_threshold: float = 0.5,
) -> torch.Tensor:
    """根据 Occupancy 生成 FTCP 有效位 mask。

    规则：
    - Occupancy 的有效行数决定 SITE_COOR / SITE_OCCU 的有效行数上限，其余行清零。
    - Occupancy 的有效列数决定 Element / Property / Occupancy 的有效列范围，其余列清零。
    - Lattice 与 Coordinate 只使用前三列。
    - ZERO_ROW 的 real-space (width_real) 作为 padding 恒为 0。
    - Property 若某一行在有效元素列上全为 0，则对应 reciprocal 的 F_hkl 行视为无效（置 0，mask=False）。
    """
    if ftcp.ndim != 2:
        raise ValueError(f"ftcp 必须是 2D (H,W)，但得到: {tuple(ftcp.shape)}")

    H, W = ftcp.shape
    rows = layout["rows"]
    width_real = int(layout["width_real"])

    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    r_ELM_s, r_ELM_e = rows["ELM"]
    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    occu = ftcp[r_SO_s:r_SO_e, c0:c1]
    if occu.numel() == 0:
        return torch.zeros((H, W), dtype=torch.bool, device=ftcp.device)

    row_max = occu.max(dim=1).values
    row_active = row_max >= occu_threshold
    if row_active.any():
        last_row = int(torch.nonzero(row_active, as_tuple=False)[-1].item())
        nsites = min(last_row + 1, r_SO_e - r_SO_s)
    else:
        nsites = 0

    if nsites > 0:
        occu_active = occu[:nsites]
        col_max = occu_active.max(dim=0).values
        col_active = col_max >= occu_threshold
    else:
        col_active = torch.zeros((c1 - c0,), dtype=torch.bool, device=ftcp.device)

    if col_active.any():
        last_col = int(torch.nonzero(col_active, as_tuple=False)[-1].item())
        nelements = min(last_col + 1, c1 - c0)
    else:
        nelements = 0

    mask = torch.zeros((H, W), dtype=torch.bool, device=ftcp.device)

    if nelements > 0:
        mask[r_ELM_s:r_ELM_e, c0 : c0 + nelements] = True

    mask[r_LATT_s:r_LATT_e, c0 : c0 + 3] = True

    if nsites > 0:
        mask[r_SC_s : r_SC_s + nsites, c0 : c0 + 3] = True
        if nelements > 0:
            mask[r_SO_s : r_SO_s + nsites, c0 : c0 + nelements] = True

    if nelements > 0:
        mask[r_EP_s:r_EP_e, c0 : c0 + nelements] = True

    r_g = r_SO_e
    mask[r_g, c2:c3] = True

    if nelements > 0:
        prop_block = ftcp[r_EP_s:r_EP_e, c0 : c0 + nelements]
        valid_prop_rows = prop_block.abs().sum(dim=1) > 0
        if valid_prop_rows.any():
            mask[r_EP_s:r_EP_e, c2:c3] = valid_prop_rows.unsqueeze(1)

    return mask


def sanitize_ftcp_by_occupancy(
    ftcp: torch.Tensor,
    layout: Dict,
    occu_threshold: float = 0.5,
    coord_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """基于 Occupancy 推断 mask，并将无效位置清零，同时强制关键结构约束。"""
    if ftcp.ndim != 2:
        raise ValueError(f"ftcp 必须是 2D (H,W)，但得到: {tuple(ftcp.shape)}")

    x = ftcp.clone()

    H, W = x.shape
    rows = layout["rows"]
    width_real = int(layout["width_real"])

    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    r_ELM_s, r_ELM_e = rows["ELM"]
    r_LATT_s, r_LATT_e = rows["LATT"]
    r_SC_s, r_SC_e = rows["SITE_COOR"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]
    r_EP_s, r_EP_e = rows["ELM_PROP"]

    r_g = r_SO_e

    occu = x[r_SO_s:r_SO_e, c0:c1]
    if occu.numel() == 0:
        mask = torch.zeros((H, W), dtype=torch.bool, device=x.device)
        x.zero_()
        return x, mask

    row_max, row_argmax = occu.max(dim=1)
    row_active = row_max >= occu_threshold
    if row_active.any():
        last_row = int(torch.nonzero(row_active, as_tuple=False)[-1].item())
        nsites = min(last_row + 1, r_SO_e - r_SO_s)
    else:
        nsites = 0

    if nsites > 0:
        active_rows = occu[:nsites]
        active_argmax = active_rows.argmax(dim=1)
        occu_oh = torch.zeros_like(active_rows)
        occu_oh[torch.arange(nsites, device=x.device), active_argmax] = 1.0
        occu_oh[row_max[:nsites] < occu_threshold] = 0.0
        x[r_SO_s : r_SO_s + nsites, c0:c1] = occu_oh
        x[r_SO_s + nsites : r_SO_e, c0:c1] = 0.0
        col_active = occu_oh.sum(dim=0) > 0
    else:
        x[r_SO_s:r_SO_e, c0:c1] = 0.0
        col_active = torch.zeros((c1 - c0,), dtype=torch.bool, device=x.device)

    if col_active.any():
        last_col = int(torch.nonzero(col_active, as_tuple=False)[-1].item())
        nelements = min(last_col + 1, c1 - c0)
    else:
        nelements = 0

    if nelements > 0:
        elm_block = x[r_ELM_s:r_ELM_e, c0 : c0 + nelements]
        elm_idx = elm_block.argmax(dim=0)
        elm_oh = torch.zeros_like(elm_block)
        elm_oh[elm_idx, torch.arange(nelements, device=x.device)] = 1.0
        x[r_ELM_s:r_ELM_e, c0 : c0 + nelements] = elm_oh

    x[r_ELM_s:r_ELM_e, c0 + nelements : c1] = 0.0

    x[r_LATT_s:r_LATT_e, c0 + 3 : c1] = 0.0

    x[r_SC_s:r_SC_e, c0 + 3 : c1] = 0.0
    if nsites > 0:
        x[r_SC_s : r_SC_s + nsites, c0 : c0 + 3] = x[
            r_SC_s : r_SC_s + nsites, c0 : c0 + 3
        ].clamp(min=0.0, max=1.0 - coord_eps)
        x[r_SC_s + nsites : r_SC_e, c0 : c0 + 3] = 0.0
    else:
        x[r_SC_s:r_SC_e, c0 : c0 + 3] = 0.0

    x[r_SO_s:r_SO_e, c0 + nelements : c1] = 0.0

    x[r_g, c0:c1] = 0.0

    if nelements > 0:
        x[r_EP_s:r_EP_e, c0 + nelements : c1] = 0.0
        prop_active = x[r_EP_s:r_EP_e, c0 : c0 + nelements]
        valid_prop_rows = prop_active.abs().sum(dim=1) > 0
    else:
        x[r_EP_s:r_EP_e, c0:c1] = 0.0
        valid_prop_rows = torch.zeros((r_EP_e - r_EP_s,), dtype=torch.bool, device=x.device)

    g_keep = x[r_g, c2:c3].clamp(min=0.0, max=1.0)
    F_keep = x[r_EP_s:r_EP_e, c2:c3]

    x[:, c2:c3] = 0.0
    x[r_g, c2:c3] = g_keep

    if valid_prop_rows.any():
        x[r_EP_s:r_EP_e, c2:c3] = torch.where(
            valid_prop_rows.unsqueeze(1),
            F_keep,
            torch.zeros_like(F_keep),
        )

    mask = build_mask_from_occupancy(x, layout, occu_threshold=occu_threshold)
    x = torch.where(mask, x, torch.zeros_like(x))
    return x, mask


def _load_element_list(element_path: Optional[str] = None):
    """加载 element.pkl，返回元素符号列表（索引与 FTCP 的 ELM 行对齐）。"""
    if element_path is None:
        element_path = _default_data_path("element.pkl")
    return joblib.load(element_path)


def _reduced_comp_tuple(struct: Structure):
    """将结构的元素计数约化为可比较的化学计量 tuple。"""
    comp = struct.composition.as_dict()
    items = sorted([(str(k), int(v)) for k, v in comp.items() if v > 0], key=lambda x: x[0])
    if not items:
        return tuple()
    counts = np.array([c for _, c in items], dtype=np.int64)
    g = int(np.gcd.reduce(counts)) if counts.size else 1
    if g <= 0:
        g = 1
    return tuple([(e, int(c // g)) for e, c in items])


def _smact_inputs_from_structure(struct: Structure):
    """从 pymatgen Structure 提取 smact 筛选所需的 (comp, count)。"""
    elem_counter = {}
    for el in struct.composition.elements:
        z = int(el.Z)
        c = int(round(float(struct.composition[el])))
        if c > 0:
            elem_counter[z] = elem_counter.get(z, 0) + c

    if not elem_counter:
        return [], []

    comp = sorted(elem_counter.keys())
    counts = np.array([elem_counter[e] for e in comp], dtype=np.int64)
    g = int(np.gcd.reduce(counts)) if counts.size else 1
    if g <= 0:
        g = 1
    count = (counts // g).astype(int).tolist()
    return comp, count


def _smact_validity(comp, count, use_pauling_test: bool = True, include_alloys: bool = True) -> bool:
    """最小 smact 组成有效性筛选（与 common/eval_utils.py 保持一致口径）。"""
    elem_symbols = tuple([Element.from_Z(int(z)).symbol for z in comp])
    if len(set(elem_symbols)) == 1:
        return True

    if include_alloys:
        is_metal_list = [s in smact.metals for s in elem_symbols]
        if all(is_metal_list):
            return True

    space = smact.element_dictionary(elem_symbols)
    smact_elems = [e[1] for e in space.items()]
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = [e.oxidation_states for e in smact_elems]

    max_comb = 100000
    total_comb = 1
    for ox in ox_combos:
        total_comb *= len(ox)
        if total_comb > max_comb:
            return False

    threshold = int(np.max(count)) if len(count) > 0 else 0
    stoichs = [(int(c),) for c in count]

    for ox_states in itertools.product(*ox_combos):
        cn_e, cn_r = smact.neutral_ratios(ox_states, stoichs=stoichs, threshold=threshold)
        if not cn_e:
            continue

        if use_pauling_test:
            try:
                electroneg_ok = pauling_test(ox_states, electronegs)
            except TypeError:
                electroneg_ok = True
        else:
            electroneg_ok = True

        if electroneg_ok and len(cn_r) > 0:
            return True

    return False


def _structure_validity(crystal: Structure, cutoff: float = 0.5) -> bool:
    """最小结构有效性筛选：最近邻距离与体积下限（与 common/eval_utils.py 保持一致口径）。"""
    try:
        dist_mat = crystal.distance_matrix
    except Exception:
        return False
    dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * (cutoff + 10.0))
    if float(dist_mat.min()) < float(cutoff) or float(crystal.volume) < 0.1:
        return False
    return True


def ftcp_to_structure_from_postprocess(
    ftcp: torch.Tensor,
    layout: Dict,
    elm_str,
    occu_threshold: float = 0.5,
    coord_eps: float = 1e-6,
) -> Optional[Structure]:
    """将单个 FTCP(已反归一化)按后处理规则解析为 pymatgen Structure。

    解析逻辑严格依赖后处理后的 SITE_OCCU 来判定哪些行是真实原子，以及每个原子对应哪个元素 slot。
    """
    if ftcp.ndim != 2:
        return None

    rows = layout["rows"]
    width_real = int(layout["width_real"])

    r_ELM_s, r_ELM_e = rows["ELM"]
    r_LATT_s, _ = rows["LATT"]
    r_SC_s, _ = rows["SITE_COOR"]
    r_SO_s, r_SO_e = rows["SITE_OCCU"]

    c0, c1 = 0, width_real

    occu = ftcp[r_SO_s:r_SO_e, c0:c1]
    if occu.numel() == 0:
        return None

    row_max, row_slot = occu.max(dim=1)
    active = row_max >= occu_threshold
    if not active.any():
        return None

    active_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
    site_slot = row_slot[active_idx]

    elm_block = ftcp[r_ELM_s:r_ELM_e, c0:c1]
    slot_to_symbol = {}
    used_slots = torch.unique(site_slot).tolist()
    for s in used_slots:
        if s < 0 or s >= elm_block.shape[1]:
            return None
        elm_row = int(elm_block[:, int(s)].argmax().item())
        if elm_row < 0 or elm_row >= len(elm_str):
            return None
        slot_to_symbol[int(s)] = str(elm_str[elm_row])

    species = [slot_to_symbol[int(s)] for s in site_slot.tolist()]

    coords = ftcp[r_SC_s + active_idx, c0 : c0 + 3]
    coords = coords - torch.floor(coords)
    coords = coords.clamp(min=0.0, max=1.0 - coord_eps)

    lengths = ftcp[r_LATT_s, c0 : c0 + 3].detach().cpu().numpy().astype(float)
    angles = ftcp[r_LATT_s + 1, c0 : c0 + 3].detach().cpu().numpy().astype(float)
    if float(np.min(lengths)) <= 0:
        return None

    try:
        lattice = Lattice.from_parameters(*(lengths.tolist() + angles.tolist()))
        return Structure(lattice=lattice, species=species, coords=coords.detach().cpu().numpy(), coords_are_cartesian=False)
    except Exception:
        return None


def _mae_F_nonzero_single(ftcp_gt: torch.Tensor, ftcp_rec: torch.Tensor, layout: Dict) -> float:
    """仅在 GT 的 F_hkl 非零位置计算 MAE（避免 padding/无效行的 0 稀释误差）。"""
    rows = layout["rows"]
    width_real = int(layout["width_real"])
    c2 = width_real
    r_EP_s, r_EP_e = rows["ELM_PROP"]
    F_gt = ftcp_gt[r_EP_s:r_EP_e, c2:]
    F_rec = ftcp_rec[r_EP_s:r_EP_e, c2:]
    nz = F_gt.abs() > 1e-6
    if nz.any():
        return float((F_rec - F_gt).abs()[nz].mean().item())
    return 0.0


def main() -> None:
    """
    主入口：
    1. 加载 dataset.pt 与 VAE checkpoint；
    2. 对验证集作重构，统计验证指标；
    3. 随机抽取一个验证样本，画出 GT / 重构 FTCP 对比图（已反归一化）。
    """
    args = parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = Path(__file__).resolve().parent / dataset_path

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 加载数据与模型
    data_payload = load_dataset(dataset_path)
    ftcp_all: torch.Tensor = data_payload["ftcp"].float()  # (N, H, W)
    mask_all: torch.Tensor = data_payload["mask"].bool()
    max_elms = int(data_payload["max_elms"])
    max_sites = int(data_payload["max_sites"])

    N, H, W = ftcp_all.shape

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    val_ratio = float(ckpt_args.get("val_ratio", 0.1))

    norm_params = get_norm_params_from_ckpt(ckpt)

    # 构建 VAE 并加载权重
    embedding_dim = int(ckpt_args.get("embedding_dim", 256))
    latent_dim = int(ckpt_args.get("latent_dim", 128))

    model = VAE(
        channel_dim=H,
        input_dim=W,
        embedding_dim=embedding_dim,
        latent_dim=latent_dim,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 2) 构造与训练一致的验证集索引
    _, val_indices = build_val_indices(N, val_ratio=val_ratio, seed=ckpt_args.get("seed", 42))
    val_indices = val_indices.tolist()
    if len(val_indices) == 0:
        print("验证集大小为 0，检查 val_ratio 设置。")
        return

    # 限制用于统计的样本数量
    num_val = min(len(val_indices), args.num_val)
    val_indices_eval = val_indices[:num_val]

    layout = get_ftcp_layout_meta(max_elms=max_elms, max_sites=max_sites)

    # 3) 批量重构并累计指标
    elm_str = _load_element_list()
    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

    mae_F_sum = 0.0
    match_count = 0
    drms_sum = 0.0
    count_samples = 0
    comp_valid_count = 0
    struct_valid_count = 0

    element_ce_sum = 0.0
    element_ce_count = 0.0
    latt_len_sum = 0.0
    latt_len_count = 0.0
    latt_ang_sum = 0.0
    latt_ang_count = 0.0

    mu_sum = None
    mu2_sum = None
    var_sum = None
    post_count = 0

    with torch.no_grad():
        for i in range(0, num_val, args.batch_size):
            batch_idx = val_indices_eval[i : i + args.batch_size]
            if not batch_idx:
                break

            x_orig = ftcp_all[batch_idx].to(device)  # (B, H, W)
            mask = mask_all[batch_idx].to(device)

            x_norm = apply_forward_normalization(x_orig, mask, layout, norm_params)
            x_hat_logits, mu, logvar, _ = model(x_norm, mask)

            mu_b = mu.detach().float()
            var_b = logvar.detach().float().exp()
            mu_sum_b = mu_b.sum(dim=0).cpu()
            mu2_sum_b = mu_b.pow(2).sum(dim=0).cpu()
            var_sum_b = var_b.sum(dim=0).cpu()
            if mu_sum is None:
                mu_sum = mu_sum_b
                mu2_sum = mu2_sum_b
                var_sum = var_sum_b
            else:
                mu_sum += mu_sum_b
                mu2_sum += mu2_sum_b
                var_sum += var_sum_b
            post_count += int(mu_b.shape[0])

            x_hat_norm = torch.sigmoid(x_hat_logits)

            rows = layout["rows"]
            width_real = layout["width_real"]
            c0, c1 = 0, width_real

            r_ELM_s, r_ELM_e = rows["ELM"]
            elm_logits = x_hat_logits[:, r_ELM_s:r_ELM_e, c0:c1]
            elm_mask = mask[:, r_ELM_s:r_ELM_e, c0:c1]
            valid_cols = elm_mask.any(dim=1)
            if valid_cols.any() and args.postprocess != "none":
                if args.postprocess == "prob":
                    elm_out = torch.softmax(elm_logits, dim=1)
                else:
                    elm_idx = elm_logits.argmax(dim=1, keepdim=True)
                    elm_out = torch.zeros_like(elm_logits).scatter_(1, elm_idx, 1.0)
                elm_out = elm_out * valid_cols.unsqueeze(1).float()
                x_hat_norm[:, r_ELM_s:r_ELM_e, c0:c1] = elm_out

            r_SO_s, r_SO_e = rows["SITE_OCCU"]
            so_logits = x_hat_logits[:, r_SO_s:r_SO_e, c0:c1]
            so_mask = mask[:, r_SO_s:r_SO_e, c0:c1]
            valid_rows = so_mask.any(dim=-1)
            if valid_rows.any() and args.postprocess != "none":
                valid_cols = so_mask.any(dim=1)
                so_logits = so_logits.masked_fill(~valid_cols.unsqueeze(1), -1e9)
                if args.postprocess == "prob":
                    so_out = torch.softmax(so_logits, dim=-1)
                else:
                    so_idx = so_logits.argmax(dim=-1, keepdim=True)
                    so_out = torch.zeros_like(so_logits).scatter_(-1, so_idx, 1.0)
                so_out = so_out * valid_rows.unsqueeze(-1).float()
                x_hat_norm[:, r_SO_s:r_SO_e, c0:c1] = so_out

            x_hat = apply_inverse_normalization(x_hat_norm, layout, norm_params)

            r_ELM_s, r_ELM_e = rows["ELM"]
            r_LATT_s, r_LATT_e = rows["LATT"]

            ele_logits = x_hat_logits[:, r_ELM_s:r_ELM_e, c0:c1]
            ele_x = x_orig[:, r_ELM_s:r_ELM_e, c0:c1]
            ele_mask = mask[:, r_ELM_s:r_ELM_e, c0:c1]
            valid_cols = ele_mask.any(dim=1)
            if valid_cols.any():
                ele_logits_ce = ele_logits.permute(0, 2, 1).reshape(-1, ele_logits.shape[1])
                ele_target_ce = ele_x.permute(0, 2, 1).argmax(dim=-1).reshape(-1)
                ce_ele = F.cross_entropy(ele_logits_ce, ele_target_ce, reduction="none").view(ele_logits.shape[0], -1)
                element_ce_sum += float(ce_ele[valid_cols].sum().item())
                element_ce_count += float(valid_cols.sum().item())

            len_row = r_LATT_s
            ang_row = r_LATT_s + 1
            len_mask = mask[:, len_row : len_row + 1, c0 : c0 + 3]
            ang_mask = mask[:, ang_row : ang_row + 1, c0 : c0 + 3]
            len_diff = (x_hat[:, len_row : len_row + 1, c0 : c0 + 3] - x_orig[:, len_row : len_row + 1, c0 : c0 + 3]).abs()
            ang_diff = (x_hat[:, ang_row : ang_row + 1, c0 : c0 + 3] - x_orig[:, ang_row : ang_row + 1, c0 : c0 + 3]).abs()
            if len_mask.any():
                latt_len_sum += float(len_diff[len_mask].sum().item())
                latt_len_count += float(len_mask.sum().item())
            if ang_mask.any():
                latt_ang_sum += float(ang_diff[ang_mask].sum().item())
                latt_ang_count += float(ang_mask.sum().item())

            B = x_orig.shape[0]
            for b in range(B):
                ftcp_gt = x_orig[b].detach().cpu()
                ftcp_rec = x_hat[b].detach().cpu()

                mae_F_sum += _mae_F_nonzero_single(ftcp_gt, ftcp_rec, layout)

                ftcp_gt_pp, _ = sanitize_ftcp_by_occupancy(
                    ftcp_gt, layout, occu_threshold=args.occu_threshold
                )
                ftcp_rec_pp, _ = sanitize_ftcp_by_occupancy(
                    ftcp_rec, layout, occu_threshold=args.occu_threshold
                )

                gt_struct = ftcp_to_structure_from_postprocess(
                    ftcp_gt_pp, layout, elm_str, occu_threshold=args.occu_threshold
                )
                pred_struct = ftcp_to_structure_from_postprocess(
                    ftcp_rec_pp, layout, elm_str, occu_threshold=args.occu_threshold
                )

                if pred_struct is not None:
                    pred_comp, pred_count = _smact_inputs_from_structure(pred_struct)
                    pred_comp_valid = _smact_validity(pred_comp, pred_count)
                    pred_struct_valid = _structure_validity(pred_struct) if pred_comp_valid else False
                    if pred_comp_valid:
                        comp_valid_count += 1
                    if pred_comp_valid and pred_struct_valid:
                        struct_valid_count += 1

                if (gt_struct is not None) and (pred_struct is not None):
                    pred_comp, pred_count = _smact_inputs_from_structure(pred_struct)
                    pred_comp_valid = _smact_validity(pred_comp, pred_count)
                    pred_struct_valid = _structure_validity(pred_struct) if pred_comp_valid else False

                    if pred_comp_valid and pred_struct_valid:
                        if _reduced_comp_tuple(gt_struct) == _reduced_comp_tuple(pred_struct):
                            rms_dist = matcher.get_rms_dist(pred_struct, gt_struct)
                            if rms_dist is not None:
                                match_count += 1
                                drms_sum += float(rms_dist[0])

                count_samples += 1

    if count_samples == 0:
        print("未能对任何验证样本计算指标。")
        return

    match_rate = float(match_count) / float(count_samples)
    d_rms = None if match_count == 0 else float(drms_sum) / float(match_count)
    mae_F_nonzero = float(mae_F_sum) / float(count_samples)
    valid_comp_rate = float(comp_valid_count) / float(count_samples)
    valid_struct_rate = float(struct_valid_count) / float(count_samples)

    metrics_out = {
        "match_rate": match_rate,
        "d_rms": d_rms,
        "mae_F_nonzero": mae_F_nonzero,
        "valid_comp_rate": valid_comp_rate,
        "valid_struct_rate": valid_struct_rate,
    }

    if post_count > 0:
        mu_mean = mu_sum / float(post_count)
        second_moment = (mu2_sum + var_sum) / float(post_count)
        var = (second_moment - mu_mean.pow(2)).clamp(min=1e-8)
        agg_post_kl = float((0.5 * (mu_mean.pow(2) + var - var.log() - 1.0)).sum().item())
        metrics_out["agg_post_kl_per_dim"] = agg_post_kl / float(mu_mean.numel())

    print("==== VAE 重构验证指标（基于后处理表解析 + 原始尺度） ====")
    for k in ["match_rate", "d_rms", "mae_F_nonzero", "valid_comp_rate", "valid_struct_rate", "agg_post_kl_per_dim"]:
        if k in metrics_out:
            v = metrics_out[k]
            if v is None:
                print(f"{k}: None")
            else:
                print(f"{k}: {v:.6f}")

    metrics_path = out_dir / "vae_reconstruction_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"指标已保存到: {metrics_path}")

    errors_out = {
        "element_ce": None if element_ce_count == 0 else element_ce_sum / element_ce_count,
        "latt_length_mae": None if latt_len_count == 0 else latt_len_sum / latt_len_count,
        "latt_angle_mae": None if latt_ang_count == 0 else latt_ang_sum / latt_ang_count,
    }
    errors_path = out_dir / "vae_block_errors.json"
    with open(errors_path, "w") as f:
        json.dump(errors_out, f, indent=2)
    print(f"block指标已保存到: {errors_path}")

    if args.num_gen > 0:
        gen_total = int(args.num_gen)
        gen_bs = int(args.gen_batch_size)
        torch.manual_seed(args.gen_seed)

        rows = layout["rows"]
        width_real = layout["width_real"]
        c0, c1 = 0, width_real
        r_ELM_s, r_ELM_e = rows["ELM"]
        r_SO_s, r_SO_e = rows["SITE_OCCU"]

        gen_comp_valid = 0
        gen_struct_valid = 0
        gen_count = 0

        with torch.no_grad():
            for i in range(0, gen_total, gen_bs):
                cur_bs = min(gen_bs, gen_total - i)
                z = torch.randn(cur_bs, latent_dim, device=device)
                x_hat_logits = model.decode(z)
                x_hat_norm = torch.sigmoid(x_hat_logits)

                if args.postprocess != "none":
                    elm_logits = x_hat_logits[:, r_ELM_s:r_ELM_e, c0:c1]
                    if args.postprocess == "prob":
                        elm_out = torch.softmax(elm_logits, dim=1)
                    else:
                        elm_idx = elm_logits.argmax(dim=1, keepdim=True)
                        elm_out = torch.zeros_like(elm_logits).scatter_(1, elm_idx, 1.0)
                    x_hat_norm[:, r_ELM_s:r_ELM_e, c0:c1] = elm_out

                    so_logits = x_hat_logits[:, r_SO_s:r_SO_e, c0:c1]
                    if args.postprocess == "prob":
                        so_out = torch.softmax(so_logits, dim=-1)
                    else:
                        so_idx = so_logits.argmax(dim=-1, keepdim=True)
                        so_out = torch.zeros_like(so_logits).scatter_(-1, so_idx, 1.0)
                    x_hat_norm[:, r_SO_s:r_SO_e, c0:c1] = so_out

                x_hat = apply_inverse_normalization(x_hat_norm, layout, norm_params)

                for b in range(x_hat.shape[0]):
                    ftcp_gen = x_hat[b].detach().cpu()
                    ftcp_gen_pp, _ = sanitize_ftcp_by_occupancy(
                        ftcp_gen, layout, occu_threshold=args.occu_threshold
                    )
                    pred_struct = ftcp_to_structure_from_postprocess(
                        ftcp_gen_pp, layout, elm_str, occu_threshold=args.occu_threshold
                    )
                    if pred_struct is not None:
                        pred_comp, pred_count = _smact_inputs_from_structure(pred_struct)
                        pred_comp_valid = _smact_validity(pred_comp, pred_count)
                        if pred_comp_valid:
                            gen_comp_valid += 1
                        if pred_comp_valid and _structure_validity(pred_struct):
                            gen_struct_valid += 1
                    gen_count += 1

        gen_metrics = {
            "n_samples": gen_count,
            "valid_comp_rate": 0.0 if gen_count == 0 else float(gen_comp_valid) / float(gen_count),
            "valid_struct_rate": 0.0 if gen_count == 0 else float(gen_struct_valid) / float(gen_count),
        }
        gen_path = out_dir / "vae_prior_validity.json"
        with open(gen_path, "w") as f:
            json.dump(gen_metrics, f, indent=2)
        print(f"生成有效性指标已保存到: {gen_path}")

    # 4) 抽一个验证样本画 GT / 重构对比图
    """ if args.sample_index >= 0 and args.sample_index < len(val_indices):
        sample_global_idx = val_indices[args.sample_index]
    else:
        # 随机从验证集抽一个
        sample_global_idx = np.random.choice(val_indices)

    with torch.no_grad():
        x_orig = ftcp_all[sample_global_idx : sample_global_idx + 1].to(device)  # (1, H, W)
        mask = mask_all[sample_global_idx].to(device)

        x_norm = apply_forward_normalization(x_orig, mask.unsqueeze(0), layout, norm_params)

        mask_ = mask.unsqueeze(0)
        x_hat_logits, mu, logvar, _ = model(x_norm, mask_)

        x_hat_norm = torch.sigmoid(x_hat_logits)

        rows = layout["rows"]
        width_real = layout["width_real"]
        c0, c1 = 0, width_real

        r_ELM_s, r_ELM_e = rows["ELM"]
        elm_logits = x_hat_logits[:, r_ELM_s:r_ELM_e, c0:c1]
        elm_mask = mask_[:, r_ELM_s:r_ELM_e, c0:c1]
        valid_cols = elm_mask.any(dim=1)
        if valid_cols.any() and args.postprocess != "none":
            if args.postprocess == "prob":
                elm_out = torch.softmax(elm_logits, dim=1)
            else:
                elm_idx = elm_logits.argmax(dim=1, keepdim=True)
                elm_out = torch.zeros_like(elm_logits).scatter_(1, elm_idx, 1.0)
            elm_out = elm_out * valid_cols.unsqueeze(1).float()
            x_hat_norm[:, r_ELM_s:r_ELM_e, c0:c1] = elm_out

        r_SO_s, r_SO_e = rows["SITE_OCCU"]
        so_logits = x_hat_logits[:, r_SO_s:r_SO_e, c0:c1]
        so_mask = mask_[:, r_SO_s:r_SO_e, c0:c1]
        valid_rows = so_mask.any(dim=-1)
        if valid_rows.any() and args.postprocess != "none":
            valid_cols = so_mask.any(dim=1)
            so_logits = so_logits.masked_fill(~valid_cols.unsqueeze(1), -1e9)
            if args.postprocess == "prob":
                so_out = torch.softmax(so_logits, dim=-1)
            else:
                so_idx = so_logits.argmax(dim=-1, keepdim=True)
                so_out = torch.zeros_like(so_logits).scatter_(-1, so_idx, 1.0)
            so_out = so_out * valid_rows.unsqueeze(-1).float()
            x_hat_norm[:, r_SO_s:r_SO_e, c0:c1] = so_out

        x_hat = apply_inverse_normalization(x_hat_norm, layout, norm_params)

        ftcp_gt_single = x_orig[0]
        if args.mask_mode == "occupancy":
            mask_eval = build_mask_from_occupancy(ftcp_gt_single, layout, occu_threshold=args.occu_threshold)
        else:
            mask_eval = mask

        ftcp_gt_single = torch.where(mask_eval, ftcp_gt_single, torch.zeros_like(ftcp_gt_single)).cpu()
        ftcp_rec_single = torch.where(mask_eval, x_hat[0], torch.zeros_like(x_hat[0])).cpu()

    png_path = out_dir / f"sample_reconstruction_idx{sample_global_idx}.png"
    plot_reconstruction_pair(ftcp_gt_single, ftcp_rec_single, mask_eval, layout, png_path)
    print(f"随机验证样本的 GT / 重构对比图已保存到: {png_path}") """


if __name__ == "__main__":
    main()