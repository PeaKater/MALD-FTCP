import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


@dataclass
class DataConfig:
    """
    LDM 数据加载配置。
    """
    data_dir: str
    latent_type: str = "mu"  # "mu" or "z"
    batch_size: int = 1024
    num_workers: int = 8
    pin_memory: bool = True
    seed: int = 42
    include_ftcp: bool = False


class LatentPropDataset(Dataset):
    """
    读取 LDM 训练所需的 latent（mu 或 z）与性质条件（prop.pt），并按 split_idx.pt 构造 train/val 子集。

    返回：
        x0: (D,) float32
        cond: dict，包含
            - band_gap: float32
            - formation_energy_per_atom: float32
            - magnetic_type_id: int64
    """

    def __init__(
        self,
        data_dir: str,
        split: str,
        latent_type: str = "mu",
        normalize_cont: bool = True,
        include_ftcp: bool = False,
    ):
        """
        初始化数据集并构造索引映射。

        参数:
            data_dir: 包含 mu.pt/z.pt/prop.pt/split_idx.pt 的目录
            split: "train" 或 "val"
            latent_type: "mu" 或 "z"
            normalize_cont: 是否对连续性质用 train 统计量做 z-score
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.latent_type = latent_type
        self.normalize_cont = normalize_cont
        self.include_ftcp = bool(include_ftcp)

        if latent_type not in ("mu", "z"):
            raise ValueError("latent_type must be 'mu' or 'z'")

        latent_path = self.data_dir / f"{latent_type}.pt"
        prop_path = self.data_dir / "prop.pt"
        split_path = self.data_dir / "split_idx.pt"

        latent_payload = torch.load(latent_path, map_location="cpu")
        prop_payload = torch.load(prop_path, map_location="cpu")
        split_payload = torch.load(split_path, map_location="cpu")

        if latent_type == "mu":
            lat = latent_payload["mu"].float()
        else:
            lat = latent_payload["z"].float()

        self.latents = lat  # (N, D)
        self.material_id = list(latent_payload.get("material_id", prop_payload.get("material_id")))
        self.D = int(self.latents.shape[1])

        if self.include_ftcp:
            dsF = torch.load(self.data_dir / "dataset_F.pt", map_location="cpu")
            self.ftcp = dsF["ftcp"].float()
            self.mask = dsF["mask"].bool()
        else:
            self.ftcp = None
            self.mask = None

        self.band_gap = prop_payload["band_gap"].float()
        self.formation_energy_per_atom = prop_payload["formation_energy_per_atom"].float()
        self.magnetic_type_id = prop_payload["magnetic_type_id"].long()
        self.magnetic_type_vocab = list(prop_payload["magnetic_type_vocab"])

        n = int(self.latents.shape[0])
        if len(self.band_gap) != n or len(self.formation_energy_per_atom) != n or len(self.magnetic_type_id) != n:
            raise RuntimeError("prop.pt 与 latent.pt 的样本数不一致，请检查对齐流程。")

        if split == "train":
            self.idx = split_payload["train_idx"].long()
        elif split == "val":
            self.idx = split_payload["val_idx"].long()
        else:
            raise ValueError("split must be 'train' or 'val'")

        train_idx = split_payload["train_idx"].long()
        bg_train = self.band_gap[train_idx]
        fe_train = self.formation_energy_per_atom[train_idx]

        self.bg_mean = float(bg_train.mean().item())
        self.bg_std = float(bg_train.std(unbiased=False).clamp(min=1e-8).item())
        self.fe_mean = float(fe_train.mean().item())
        self.fe_std = float(fe_train.std(unbiased=False).clamp(min=1e-8).item())

        lat_train = self.latents[train_idx]
        self.latent_mean = lat_train.mean(dim=0)
        self.latent_std = lat_train.std(dim=0, unbiased=False).clamp(min=1e-8)

    def __len__(self) -> int:
        return int(self.idx.numel())

    def __getitem__(self, i: int):
        """
        返回单条样本。
        """
        j = int(self.idx[i].item())
        x0 = self.latents[j].contiguous()

        bg = self.band_gap[j]
        fe = self.formation_energy_per_atom[j]
        mag = self.magnetic_type_id[j]

        if self.normalize_cont:
            bg = (bg - self.bg_mean) / self.bg_std
            fe = (fe - self.fe_mean) / self.fe_std

        cond = {
            "band_gap": bg,
            "formation_energy_per_atom": fe,
            "magnetic_type_id": mag,
        }

        if self.include_ftcp:
            return x0, cond, self.ftcp[j], self.mask[j]
        return x0, cond


def create_dataloaders(
    cfg: DataConfig,
    distributed: bool,
) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    创建 train/val DataLoader，并返回连续性质归一化统计量。

    返回:
        train_loader, val_loader, meta
    """
    ds_train = LatentPropDataset(
        cfg.data_dir,
        split="train",
        latent_type=cfg.latent_type,
        normalize_cont=True,
        include_ftcp=bool(cfg.include_ftcp),
    )
    ds_val = LatentPropDataset(
        cfg.data_dir,
        split="val",
        latent_type=cfg.latent_type,
        normalize_cont=True,
        include_ftcp=bool(cfg.include_ftcp),
    )

    if distributed:
        train_sampler = DistributedSampler(ds_train, shuffle=True, seed=cfg.seed)
        val_sampler = DistributedSampler(ds_val, shuffle=False, seed=cfg.seed)
        shuffle_train = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle_train = True

    def _collate(batch):
        x0 = torch.stack([b[0] for b in batch], dim=0)  # (B, D)
        bg = torch.stack([b[1]["band_gap"] for b in batch], dim=0).float()
        fe = torch.stack([b[1]["formation_energy_per_atom"] for b in batch], dim=0).float()
        mag = torch.stack([b[1]["magnetic_type_id"] for b in batch], dim=0).long()

        out = {
            "x0": x0,
            "band_gap": bg,
            "formation_energy_per_atom": fe,
            "magnetic_type_id": mag,
        }

        if len(batch[0]) >= 4:
            out["ftcp"] = torch.stack([b[2] for b in batch], dim=0).float()
            out["mask"] = torch.stack([b[3] for b in batch], dim=0).bool()

        return out

    train_loader = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
        collate_fn=_collate,
    )

    val_loader = DataLoader(
        ds_val,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        collate_fn=_collate,
    )

    meta = {
        "latent_dim": ds_train.D,
        "magnetic_num_classes": len(ds_train.magnetic_type_vocab),
        "magnetic_vocab": ds_train.magnetic_type_vocab,
        "bg_mean": ds_train.bg_mean,
        "bg_std": ds_train.bg_std,
        "fe_mean": ds_train.fe_mean,
        "fe_std": ds_train.fe_std,
        "latent_mean": ds_train.latent_mean,
        "latent_std": ds_train.latent_std,
    }
    return train_loader, val_loader, meta