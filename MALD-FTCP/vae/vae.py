import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.GroupNorm(channels, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResBlock2d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, padding)),
            nn.GroupNorm(channels, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, padding)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VAE(nn.Module):
    """
    干净的 FTCP VAE，仅做重建，不带性质预测。
    输入/输出形状: (B, H=278, W=64)
    """

    def __init__(
        self,
        channel_dim: int = 278,
        input_dim: int = 64,
        embedding_dim: int = 256,
        latent_dim: int = 128,
        filter_sizes: Tuple[int, int, int] = (5, 3, 3),
        strides: Tuple[int, int, int] = (2, 2, 1),
    ):
        super().__init__()

        self.channel_dim = channel_dim
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim

        fs0, fs1, fs2 = filter_sizes
        s0, s1, s2 = strides
        p0, p1, p2 = fs0 // 2, fs1 // 2, fs2 // 2

        def _same_out_len(L: int, s: int) -> int:
            return (L + s - 1) // s

        L1 = _same_out_len(channel_dim, s0)
        L2 = _same_out_len(L1, s1)
        self.map_size = _same_out_len(L2, s2)

        # 编码端: 在“行维度”做 1D 卷积，把列看作通道。
        in_channels = input_dim * 2
        self.convl1 = nn.Conv1d(in_channels, embedding_dim // 4, fs0, stride=s0, padding=p0)
        self.convl2 = nn.Conv1d(embedding_dim // 4, embedding_dim // 2, fs1, stride=s1, padding=p1)
        self.convl3 = nn.Conv1d(embedding_dim // 2, embedding_dim, fs2, stride=s2, padding=p2)

        self.gn1 = nn.GroupNorm(embedding_dim // 4, embedding_dim // 4)
        self.gn2 = nn.GroupNorm(embedding_dim // 2, embedding_dim // 2)
        self.gn3 = nn.GroupNorm(embedding_dim, embedding_dim)

        self.enc_res1 = ResBlock1d(embedding_dim // 4)
        self.enc_res2 = ResBlock1d(embedding_dim // 2)
        self.enc_res3 = ResBlock1d(embedding_dim)

        conv_flat_dim = embedding_dim * self.map_size

        self.encoder_fc = nn.Linear(conv_flat_dim, 1024)
        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

        # 解码端: 先映射回卷积特征，再用 2D 反卷积还原
        self.decoder_fc = nn.Linear(latent_dim, conv_flat_dim)

        self.gn_d1 = nn.GroupNorm(embedding_dim // 2, embedding_dim // 2)
        self.gn_d2 = nn.GroupNorm(embedding_dim // 4, embedding_dim // 4)

        self.dec_res1 = ResBlock2d(embedding_dim // 2)
        self.dec_res2 = ResBlock2d(embedding_dim // 4)

        out_pad2 = L1 - (2 * self.map_size - 1)
        out_pad3 = channel_dim - (2 * L1 - 1)
        if out_pad2 not in (0, 1) or out_pad3 not in (0, 1):
            raise ValueError(
                f"Unexpected output_padding: out_pad2={out_pad2}, out_pad3={out_pad3}, "
                f"channel_dim={channel_dim}, map_size={self.map_size}"
            )

        self.convd1 = nn.ConvTranspose2d(
            embedding_dim,
            embedding_dim // 2,
            kernel_size=(1, fs2),
            stride=(1, s2),
            padding=(0, p2),
            output_padding=(0, 0),
        )
        self.convd2 = nn.ConvTranspose2d(
            embedding_dim // 2,
            embedding_dim // 4,
            kernel_size=(1, fs1),
            stride=(1, s1),
            padding=(0, p1),
            output_padding=(0, out_pad2),
        )
        self.convd3 = nn.ConvTranspose2d(
            embedding_dim // 4,
            input_dim,
            kernel_size=(1, fs0),
            stride=(1, s0),
            padding=(0, p0),
            output_padding=(0, out_pad3),
        )

    def encode(self, x: torch.Tensor, mask: torch.Tensor):
        """
        编码器: x -> z, mu, logvar

        参数:
            x: (B, H, W) 的 FTCP 表
            mask: (B, H, W) 的 bool/float 掩码，True/1 表示有效位置

        返回:
            z: (B, latent_dim)
            mu, logvar: (B, latent_dim)
        """
        # 交换维度为 Conv1d 期望的 (B, C, L)，并在通道维拼接 mask 信息。
        x_t = x.transpose(1, 2)              # (B, W, H)
        mask_t = mask.transpose(1, 2).float()  # (B, W, H)
        x_cat = torch.cat([x_t, mask_t], dim=1)  # (B, 2W, H)

        x = self.convl1(x_cat)
        x = F.leaky_relu(self.gn1(x), 0.2)
        x = self.enc_res1(x)

        x = self.convl2(x)
        x = F.leaky_relu(self.gn2(x), 0.2)
        x = self.enc_res2(x)

        x = self.convl3(x)
        x = F.leaky_relu(self.gn3(x), 0.2)
        x = self.enc_res3(x)

        x = torch.flatten(x, start_dim=1)
        x = self.encoder_fc(x)
        x = F.silu(x)

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        logvar = torch.clamp(logvar, -10.0, 10.0)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        """
        重参数化采样 z ~ N(mu, sigma^2)。
        """
        logvar = torch.clamp(logvar, -10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor):
        """
        解码器: z -> x_hat

        参数:
            z: (B, latent_dim)

        返回:
            x_hat: (B, H, W)
        """
        x = self.decoder_fc(z)
        x = x.view(-1, self.embedding_dim, 1, self.map_size)

        x = self.convd1(x)
        x = F.leaky_relu(self.gn_d1(x), 0.2)
        x = self.dec_res1(x)

        x = self.convd2(x)
        x = F.leaky_relu(self.gn_d2(x), 0.2)
        x = self.dec_res2(x)

        x = self.convd3(x)

        x = x.squeeze(2)          # (B, input_dim, H)
        x = x.transpose(1, 2)     # (B, H, input_dim)
        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        前向传播: x, mask -> x_hat, mu, logvar, z
        """
        z, mu, logvar = self.encode(x, mask)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z