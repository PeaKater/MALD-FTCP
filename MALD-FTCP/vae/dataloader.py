import os
from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader, random_split, DistributedSampler

from data.build_FTCP_maskF import get_ftcp_layout_meta


@dataclass
class DataConfig:
    """
    数据加载相关配置。
    """
    dataset_path: str
    batch_size: int = 64
    num_workers: int = 4
    val_ratio: float = 0.1
    pin_memory: bool = True


class FTCPDataset(Dataset):
    """
    读取 dataset.pt 中的 FTCP 表达和 mask。

    dataset.pt 结构约定:
        {
            "ftcp": Tensor (N, H, W),
            "mask": Tensor (N, H, W), bool,
            "nsites": Tensor (N,),
            "material_id": list[str],
            ...
        }
    """

    def __init__(self, dataset_path: str):
        super().__init__()
        data = torch.load(dataset_path, map_location="cpu", weights_only=True)

        # FTCP 原始张量 (N, H, W)
        self.ftcp = data["ftcp"].float()
        self.mask = data["mask"].bool()   # (N, H, W)
        self.nsites = data.get("nsites", None)
        self.material_id = data.get("material_id", None)
        self.max_elms = int(data.get("max_elms"))
        self.max_sites = int(data.get("max_sites"))

        # ========================= 分块归一化 =========================
        # 仅对 lattice angles、lattice lengths 和 F_hkl 做归一化
        # 其余块保持原始尺度（如元素 one-hot、坐标、占位矩阵等）。
        N, H, W = self.ftcp.shape

        layout = get_ftcp_layout_meta(max_elms=self.max_elms, max_sites=self.max_sites)
        rows = layout["rows"]
        width_real = layout["width_real"]

        c0, c1 = 0, width_real
        c2, c3 = width_real, W

        r_LATT_s, r_LATT_e = rows["LATT"]
        r_SO_s, r_SO_e = rows["SITE_OCCU"]
        r_EP_s, r_EP_e = rows["ELM_PROP"]

        # 1) 晶格角度: 直接除以 180，将 [0,180] 缩放到 [0,1]
        len_row = r_LATT_s           # 长度 a,b,c 所在行
        ang_row = r_LATT_s + 1       # 角度 alpha,beta,gamma 所在行

        self.ftcp[:, ang_row, c0 : c0 + 3] = self.ftcp[:, ang_row, c0 : c0 + 3] / 180.0
        self.angle_scale = 180.0

        # 2) 晶格长度: 在 mask=1 的位置上做 MinMax 归一化（按列 a,b,c 分别统计）
        lengths = self.ftcp[:, len_row, c0 : c0 + 3]          # (N, 3)
        length_mask = self.mask[:, len_row, c0 : c0 + 3]      # (N, 3)

        length_min_list = []
        length_max_list = []
        for j in range(3):
            vals = lengths[:, j][length_mask[:, j]]
            if vals.numel() == 0:
                # 极端情况下没有有效样本，退化为 [0,1]
                length_min_list.append(torch.tensor(0.0))
                length_max_list.append(torch.tensor(1.0))
            else:
                length_min_list.append(vals.min())
                length_max_list.append(vals.max())

        length_min = torch.stack(length_min_list)  # (3,)
        length_max = torch.stack(length_max_list)  # (3,)
        denom_len = (length_max - length_min).clamp(min=1e-8)

        self.ftcp[:, len_row, c0 : c0 + 3] = (
            self.ftcp[:, len_row, c0 : c0 + 3] - length_min.view(1, 3)
        ) / denom_len.view(1, 3)

        self.length_min = length_min
        self.length_max = length_max

        # 3) F_hkl: 先做 sign*log1p(|F|) 压缩，再在 mask=1 位置上做 MinMax
        r_g = r_SO_e                  # g 行
        F_rows_s, F_rows_e = r_EP_s, r_EP_e

        F_block = self.ftcp[:, F_rows_s:F_rows_e, c2:c3]
        F_mask = self.mask[:, F_rows_s:F_rows_e, c2:c3]

        F_sign = torch.sign(F_block)
        F_mag = torch.log1p(F_block.abs())
        F_trans = F_sign * F_mag

        if F_mask.any():
            F_valid = F_trans[F_mask]
            F_min = F_valid.min()
            F_max = F_valid.max()
            denom_F = (F_max - F_min).clamp(min=1e-8)

            F_norm = (F_trans - F_min) / denom_F
            # 无效位置统一置 0，避免噪声
            F_norm = torch.where(F_mask, F_norm, torch.zeros_like(F_norm))
        else:
            F_min = torch.tensor(0.0)
            F_max = torch.tensor(1.0)
            F_norm = torch.zeros_like(F_block)

        self.ftcp[:, F_rows_s:F_rows_e, c2:c3] = F_norm
        self.F_min = F_min
        self.F_max = F_max
        # ======================= 分块归一化结束 =======================

    def __len__(self) -> int:
        return self.ftcp.shape[0]

    def __getitem__(self, idx: int):
        """
        返回:
            x: (H, W) 的 FTCP 表
            mask: (H, W) 的 bool 掩码
        """
        x = self.ftcp[idx]
        mask = self.mask[idx]
        return x, mask


def create_dataloaders(
    cfg: DataConfig,
    distributed: bool,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练 / 验证 DataLoader。

    参数:
        cfg: 数据配置
        distributed: 是否启用分布式训练 (DDP)

    返回:
        train_loader, val_loader
    """
    dataset = FTCPDataset(cfg.dataset_path)
    n_total = len(dataset)
    n_val = int(n_total * cfg.val_ratio)
    n_train = n_total - n_val

    train_dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
        shuffle_train = False
        shuffle_val = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle_train = True
        shuffle_val = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle_val,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader


def _ensure_logs_dir() -> str:
    """创建并返回日志目录路径。"""
    base_dir = os.path.dirname(__file__)
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    return logs_dir


if __name__ == "__main__":
    """检查分块归一化效果，并将直方图和单样本 FTCP 表格图保存到 logs 目录。"""
    import argparse
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    parser = argparse.ArgumentParser(description="可视化 FTCP 分块归一化后的分布")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="dataset.pt 的路径",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=500000,
        help="每一类最多采样的有效点个数",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=-1,
        help="指定可视化的样本 index，<0 则随机抽样",
    )
    args = parser.parse_args()

    dataset = FTCPDataset(args.dataset)
    ftcp = dataset.ftcp
    mask = dataset.mask

    layout = get_ftcp_layout_meta(max_elms=dataset.max_elms, max_sites=dataset.max_sites)
    rows = layout["rows"]
    width_real = layout["width_real"]
    _, _, W = ftcp.shape
    c0, c1 = 0, width_real
    c2, c3 = width_real, W

    len_row = rows["LATT"][0]
    ang_row = rows["LATT"][0] + 1
    F_rows_s, F_rows_e = rows["ELM_PROP"]

    def _sample_values(x: torch.Tensor, m: torch.Tensor, max_n: int) -> torch.Tensor:
        """在 mask=1 的位置上采样最多 max_n 个值。"""
        x_valid = x[m]
        if x_valid.numel() > max_n:
            idx = torch.randperm(x_valid.numel())[:max_n]
            x_valid = x_valid[idx]
        return x_valid

    logs_dir = _ensure_logs_dir()

    # 4) 随机/指定一个样本的归一化 FTCP 表格
    if len(dataset) > 0:
        if 0 <= args.index < len(dataset):
            sample_idx = args.index
        else:
            sample_idx = int(torch.randint(len(dataset), (1,)).item())

        sample_x, sample_mask = dataset[sample_idx]
        H, W = sample_x.shape

        r_ELM_s, r_ELM_e = rows["ELM"]
        r_LATT_s, r_LATT_e = rows["LATT"]
        r_SC_s, r_SC_e = rows["SITE_COOR"]
        r_SO_s, r_SO_e = rows["SITE_OCCU"]
        r_ZERO_s, r_ZERO_e = rows["ZERO_ROW"]
        r_EP_s, r_EP_e = rows["ELM_PROP"]
        r_g = r_SO_e
        r_F_s, r_F_e = r_EP_s, r_EP_e

        labels = np.zeros((H, W), dtype=int)
        labels[r_ELM_s:r_ELM_e, c0:c1] = 1
        labels[r_LATT_s:r_LATT_e, c0:c1] = 2
        labels[r_SC_s:r_SC_e, c0:c1] = 3
        labels[r_SO_s:r_SO_e, c0:c1] = 4
        labels[r_ZERO_s:r_ZERO_e, c0:c1] = 5
        labels[r_EP_s:r_EP_e, c0:c1] = 6
        labels[r_g, c2:c3] = 7
        labels[r_F_s:r_F_e, c2:c3] = 8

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

        fig_w = max(12, W * 0.25)
        fig_h = max(12, H * 0.25)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        ax.imshow(labels, aspect="auto", interpolation="nearest", cmap=cmap)

        mask_invalid = (~sample_mask).cpu().numpy()
        ax.imshow(mask_invalid, cmap="Greys", alpha=0.6, interpolation="nearest")

        sample_np = sample_x.cpu().numpy()
        for i in range(H):
            for j in range(W):
                val = sample_np[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="black",
                )

        for r in [r_ELM_e, r_LATT_e, r_SC_e, r_SO_e, r_ZERO_e, r_EP_s]:
            ax.axhline(y=r - 0.5, color="black", linewidth=0.5)
        ax.axvline(x=width_real - 0.5, color="black", linewidth=1)

        ax.set_title(f"Normalized FTCP table (sample idx={sample_idx})")
        ax.set_xlabel("Feature dimension (real-space | reciprocal-space)")
        ax.set_ylabel("Row index")

        fig.tight_layout()
        out_path = os.path.join(logs_dir, f"norm_ftcp_sample_{sample_idx}.png")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"单样本归一化 FTCP 图已保存到: {out_path}")