# backbone.py
# Conditioning-aware DiT backbone tuned for:
# - Eg (band_gap): zero-inflated continuous (many exact 0 metals + positive up to ~15eV)
# - Ef (formation_energy_per_atom): continuous with sign, mostly in [-5, 3]
# - Mag_type: long-tail discrete; treat "Unknown" as missing/untrusted (like dropped)

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


# -----------------------------
# utils
# -----------------------------
def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal timestep embedding. timesteps: (B,) int64 -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((emb.shape[0], 1), device=timesteps.device)], dim=1)
    return emb


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN style modulation: x*(1+scale)+shift"""
    return x * (1.0 + scale) + shift


def _to_bool_mask(x: Optional[torch.Tensor], B: int, device: torch.device) -> torch.Tensor:
    """Convert optional drop tensor to bool mask of shape (B,). If None -> all False."""
    if x is None:
        return torch.zeros((B,), dtype=torch.bool, device=device)
    if x.dtype == torch.bool:
        return x.view(B)
    return (x.view(B).float() > 0.5)


# -----------------------------
# loss-free, distribution-aware condition embedders
# -----------------------------
class ZeroInflatedPosScalarTokens(nn.Module):
    """
    Eg tokens (2 tokens):
      - state token: [present/missing] + [metal/nonmetal] (metal: Eg==0)
      - value token: encodes log1p(Eg) (only meaningful for nonmetal); gated small at init

    This avoids mixing "true 0" with "dropped/missing".
    """

    def __init__(self, d_model: int, hidden: int = 256, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

        # present/missing embedding shared across tokens
        self.pres_emb = nn.Embedding(2, d_model)  # 0=present, 1=missing
        nn.init.normal_(self.pres_emb.weight, mean=0.0, std=0.02)

        # metal/nonmetal embedding for state token
        self.metal_emb = nn.Embedding(2, d_model)  # 0=metal(Eg==0), 1=nonmetal(Eg>0)
        nn.init.normal_(self.metal_emb.weight, mean=0.0, std=0.02)

        # value encoder (log-gap) for value token
        self.val_mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        # start small; let it grow
        self.val_gate_logit = nn.Parameter(torch.tensor(-2.5))  # sigmoid ~ 0.075

        # learned null content for missing tokens (2 tokens)
        self.null_tokens = nn.Parameter(torch.empty(2, d_model))
        nn.init.normal_(self.null_tokens, mean=0.0, std=0.02)

    def forward(self, eg: torch.Tensor, is_missing: torch.Tensor) -> torch.Tensor:
        """
        eg: (B,)
        is_missing: (B,) bool
        returns: (B, 2, d_model) -> [state_token, value_token]
        """
        B = eg.shape[0]
        device = eg.device

        miss = is_missing.to(torch.long)  # 0/1
        pres = self.pres_emb(miss)        # (B,d)

        # metal flag only meaningful when present
        is_metal = (eg.abs() < self.eps)  # Eg==0
        metal_id = (~is_metal).to(torch.long)  # 0 metal, 1 nonmetal
        metal_vec = self.metal_emb(metal_id)   # (B,d)

        # value = log1p(Eg) for nonmetal; for metal just 0
        eg_pos = eg.clamp_min(0.0)
        v = torch.log1p(eg_pos).unsqueeze(1)  # (B,1)
        v_feat = self.val_mlp(v)              # (B,d)
        v_feat = torch.sigmoid(self.val_gate_logit) * v_feat

        # mask value for metal (keep 0) and for missing (handled below)
        nonmetal_mask = (~is_metal).to(v_feat.dtype).unsqueeze(1)  # (B,1)
        v_feat = v_feat * nonmetal_mask

        # compose tokens
        state_tok = pres + metal_vec
        value_tok = pres + v_feat

        toks = torch.stack([state_tok, value_tok], dim=1)  # (B,2,d)

        # overwrite missing with learned nulls (+ presence embedding already indicates missing)
        if is_missing.any():
            null = self.null_tokens.unsqueeze(0).expand(B, -1, -1)  # (B,2,d)
            mask = is_missing.view(B, 1, 1).to(toks.dtype)
            toks = toks * (1.0 - mask) + null * mask

        return toks


class SignedScalarTokens(nn.Module):
    """
    Ef tokens (2 tokens):
      - sign token: [present/missing] + sign embedding (-/0/+)
      - value token: encodes log1p(|Ef|) plus signed hint; gated small at init
    """

    def __init__(self, d_model: int, hidden: int = 256, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

        self.pres_emb = nn.Embedding(2, d_model)  # 0=present, 1=missing
        nn.init.normal_(self.pres_emb.weight, mean=0.0, std=0.02)

        # sign id: 0=neg, 1=zero, 2=pos
        self.sign_emb = nn.Embedding(3, d_model)
        nn.init.normal_(self.sign_emb.weight, mean=0.0, std=0.02)

        # value encoder: [log1p(|Ef|), sign_float]
        self.val_mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        self.val_gate_logit = nn.Parameter(torch.tensor(-2.0))  # sigmoid ~ 0.12

        self.null_tokens = nn.Parameter(torch.empty(2, d_model))
        nn.init.normal_(self.null_tokens, mean=0.0, std=0.02)

    def forward(self, ef: torch.Tensor, is_missing: torch.Tensor) -> torch.Tensor:
        """
        ef: (B,)
        is_missing: (B,) bool
        returns: (B, 2, d_model) -> [sign_token, value_token]
        """
        B = ef.shape[0]
        miss = is_missing.to(torch.long)
        pres = self.pres_emb(miss)  # (B,d)

        # sign id
        neg = ef < -self.eps
        pos = ef > self.eps
        sign_id = torch.where(neg, torch.zeros_like(miss), torch.where(pos, torch.full_like(miss, 2), torch.ones_like(miss)))
        sign_vec = self.sign_emb(sign_id)  # (B,d)

        sign_float = torch.where(neg, torch.full_like(ef, -1.0), torch.where(pos, torch.full_like(ef, 1.0), torch.zeros_like(ef)))
        mag = torch.log1p(ef.abs()).unsqueeze(1)           # (B,1)
        s = sign_float.unsqueeze(1)                        # (B,1)
        val_in = torch.cat([mag, s], dim=1)                # (B,2)
        val_feat = self.val_mlp(val_in)                    # (B,d)
        val_feat = torch.sigmoid(self.val_gate_logit) * val_feat

        sign_tok = pres + sign_vec
        value_tok = pres + val_feat
        toks = torch.stack([sign_tok, value_tok], dim=1)  # (B,2,d)

        if is_missing.any():
            null = self.null_tokens.unsqueeze(0).expand(B, -1, -1)  # (B,2,d)
            mask = is_missing.view(B, 1, 1).to(toks.dtype)
            toks = toks * (1.0 - mask) + null * mask

        return toks


class FactorizedClassToken(nn.Module):
    """
    Mag token (1 token):
      - factorized embedding: base + alpha * proj(code[class])
      - plus presence embedding (present/missing)
    Tail-friendly without extra loss.
    """

    def __init__(self, num_classes: int, d_model: int, rank: int = 32):
        super().__init__()
        self.pres_emb = nn.Embedding(2, d_model)  # 0=present, 1=missing
        nn.init.normal_(self.pres_emb.weight, mean=0.0, std=0.02)

        self.base = nn.Parameter(torch.zeros(d_model))
        self.code = nn.Embedding(num_classes, rank)
        nn.init.normal_(self.code.weight, mean=0.0, std=0.02)

        self.proj = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)

        self.alpha_logit = nn.Parameter(torch.tensor(-2.0))  # residual starts small

        self.null_token = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.null_token, mean=0.0, std=0.02)

    def forward(self, cls_id: torch.Tensor, is_missing: torch.Tensor) -> torch.Tensor:
        """
        cls_id: (B,) long
        is_missing: (B,) bool
        returns: (B, 1, d_model)
        """
        B = cls_id.shape[0]
        miss = is_missing.to(torch.long)
        pres = self.pres_emb(miss)  # (B,d)

        res = self.proj(self.code(cls_id))
        res = torch.sigmoid(self.alpha_logit) * res

        tok = pres + self.base.unsqueeze(0) + res  # (B,d)

        if is_missing.any():
            null = self.null_token.unsqueeze(0).expand(B, -1)
            mask = is_missing.view(B, 1).to(tok.dtype)
            tok = tok * (1.0 - mask) + null * mask

        return tok.unsqueeze(1)  # (B,1,d)


# -----------------------------
# DiT blocks
# -----------------------------
class DiTBlock(nn.Module):
    """
    AdaLN-Zero + Self-Attn + Cross-Attn + MLP.
    Cross-Attn injection is additionally scaled by a learned scalar (sigmoid), initialized small but non-zero.
    Gates are tanh-limited for sampling stability (without relying on EMA).
    """

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        self.norm_ca = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn_ca = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cond_ln = nn.LayerNorm(d_model, elementwise_affine=True)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(d_model * mlp_ratio), d_model),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        # sigmoid(-4) ~ 0.018: cross-attn learns early but stays gentle
        self.ca_alpha_logit = nn.Parameter(torch.tensor(-4.0))

    def forward(self, x: torch.Tensor, c: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        (
            shift_msa, scale_msa, gate_msa,
            shift_ca,  scale_ca,  gate_ca,
            shift_mlp, scale_mlp, gate_mlp
        ) = self.adaLN_modulation(c).chunk(9, dim=-1)

        gate_msa = torch.tanh(gate_msa)
        gate_ca = torch.tanh(gate_ca)
        gate_mlp = torch.tanh(gate_mlp)

        # Self-Attn
        h = _modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * h

        # Cross-Attn
        q = _modulate(self.norm_ca(x), shift_ca.unsqueeze(1), scale_ca.unsqueeze(1))
        kv = self.cond_ln(cond_tokens)
        h, _ = self.attn_ca(q, kv, kv, need_weights=False)
        ca_scale = torch.sigmoid(self.ca_alpha_logit)
        x = x + (ca_scale * gate_ca).unsqueeze(1) * h

        # MLP
        h = _modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
        h = self.mlp(h)
        x = x + gate_mlp.unsqueeze(1) * h
        return x


class FinalLayer(nn.Module):
    """AdaLN-Zero + projection to token_dim. Projection is zero-init for stability."""

    def __init__(self, d_model: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        self.proj = nn.Linear(d_model, out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = _modulate(self.norm(x), shift.unsqueeze(1), scale.unsqueeze(1))
        return self.proj(x)


# -----------------------------
# Config + main model
# -----------------------------
@dataclass
class DiTConfig:
    latent_dim: int = 256
    patch_size: int = 16
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    mlp_ratio: float = 4.0
    time_embed_dim: int = 256
    cond_embed_dim: int = 256
    magnetic_num_classes: int = 5
    magnetic_unknown_id: Optional[int] = None  # if None, defaults to num_classes-1

    # optional struct head (keep compatibility)
    struct_head: bool = False
    max_sites: int = 0
    width_real: int = 0


class DiT1D(nn.Module):
    """
    1D latent DiT:
      - x split into tokens
      - time -> c (AdaLN)
      - condition -> 5 tokens:
          Eg_state, Eg_value, Ef_sign, Ef_value, Mag
        Unknown Mag is treated as missing/untrusted (same behavior as CFG drop).
    """

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        if cfg.latent_dim % cfg.patch_size != 0:
            raise ValueError("latent_dim must be divisible by patch_size")

        self.cfg = cfg
        self.n_tokens = cfg.latent_dim // cfg.patch_size
        self.token_dim = cfg.patch_size

        self.x_in = nn.Linear(self.token_dim, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, cfg.d_model))

        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_embed_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # condition tokenizers
        self.eg_tokens = ZeroInflatedPosScalarTokens(cfg.d_model, hidden=cfg.cond_embed_dim)
        self.ef_tokens = SignedScalarTokens(cfg.d_model, hidden=cfg.cond_embed_dim)

        self.mag_unknown_id = cfg.magnetic_unknown_id
        if self.mag_unknown_id is None:
            self.mag_unknown_id = int(cfg.magnetic_num_classes) - 1

        self.mag_token = FactorizedClassToken(cfg.magnetic_num_classes, cfg.d_model, rank=32)

        # cond token type+pos embeddings for 5 slots
        self.n_cond_tokens = 5
        self.cond_type = nn.Parameter(torch.empty(self.n_cond_tokens, cfg.d_model))
        self.cond_pos = nn.Parameter(torch.empty(self.n_cond_tokens, cfg.d_model))
        nn.init.normal_(self.cond_type, mean=0.0, std=0.02)
        nn.init.normal_(self.cond_pos, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [DiTBlock(cfg.d_model, cfg.n_heads, mlp_ratio=cfg.mlp_ratio) for _ in range(cfg.n_layers)]
        )
        self.final = FinalLayer(cfg.d_model, self.token_dim)

        # optional struct head (kept for compatibility)
        self.use_struct_head = bool(getattr(cfg, "struct_head", False))
        self.max_sites = int(getattr(cfg, "max_sites", 0))
        self.width_real = int(getattr(cfg, "width_real", 0))
        if self.use_struct_head and (self.max_sites > 0) and (self.width_real > 0):
            self._init_struct_head(self.max_sites, self.width_real)

    def _init_struct_head(self, max_sites: int, width_real: int) -> None:
        hid = self.cfg.d_model
        self.struct_latt = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model, elementwise_affine=False),
            nn.Linear(self.cfg.d_model, hid),
            nn.GELU(),
            nn.Linear(hid, 6),
        )
        self.struct_coord = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model, elementwise_affine=False),
            nn.Linear(self.cfg.d_model, hid),
            nn.GELU(),
            nn.Linear(hid, 3 * max_sites),
        )
        self.struct_occu = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model, elementwise_affine=False),
            nn.Linear(self.cfg.d_model, hid),
            nn.GELU(),
            nn.Linear(hid, max_sites * width_real),
        )

    def enable_struct_head(self, max_sites: int, width_real: int) -> None:
        self.use_struct_head = True
        self.max_sites = int(max_sites)
        self.width_real = int(width_real)
        self._init_struct_head(self.max_sites, self.width_real)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        band_gap: torch.Tensor,  # Eg
        formation_energy_per_atom: torch.Tensor,  # Ef
        magnetic_type_id: torch.Tensor,
        drop_band_gap: Optional[torch.Tensor] = None,
        drop_formation_energy: Optional[torch.Tensor] = None,
        drop_magnetic_type: Optional[torch.Tensor] = None,
        return_struct: bool = False,
    ):
        B, D = x.shape
        device = x.device

        # tokens
        x_tok = self.x_in(x.view(B, self.n_tokens, self.token_dim))
        x_tok = x_tok + self.pos_embed

        # time -> c
        t_emb = timestep_embedding(t, self.cfg.time_embed_dim)
        c = self.time_mlp(t_emb)

        # CFG drop masks
        eg_missing = _to_bool_mask(drop_band_gap, B, device)
        ef_missing = _to_bool_mask(drop_formation_energy, B, device)

        mag_missing = _to_bool_mask(drop_magnetic_type, B, device)
        # treat Unknown as missing/untrusted
        mag_unknown = (magnetic_type_id.view(B) == int(self.mag_unknown_id))
        mag_missing = mag_missing | mag_unknown

        # build condition tokens (5 tokens)
        eg_toks = self.eg_tokens(band_gap.view(B), eg_missing)                      # (B,2,d)
        ef_toks = self.ef_tokens(formation_energy_per_atom.view(B), ef_missing)    # (B,2,d)

        # for mag: if missing, class id still required but ignored; set to 0 to avoid OOB
        mag_id = magnetic_type_id.view(B).clone()
        mag_id = torch.where(mag_missing, torch.zeros_like(mag_id), mag_id)
        mag_tok = self.mag_token(mag_id, mag_missing)                               # (B,1,d)

        cond_tokens = torch.cat([eg_toks, ef_toks, mag_tok], dim=1)                 # (B,5,d)

        # add token identity bias (type + position)
        cond_tokens = cond_tokens + self.cond_type.unsqueeze(0) + self.cond_pos.unsqueeze(0)

        # blocks
        for blk in self.blocks:
            x_tok = blk(x_tok, c, cond_tokens)

        feats = x_tok
        x_tok = self.final(feats, c)
        latent = x_tok.reshape(B, D)

        if self.use_struct_head and return_struct:
            x_pool = feats.mean(dim=1)
            latt = torch.sigmoid(self.struct_latt(x_pool)).view(B, 2, 3)
            coord = (self.struct_coord(x_pool) % 1.0).view(B, self.max_sites, 3)
            occu_logits = self.struct_occu(x_pool).view(B, self.max_sites, self.width_real)
            return latent, {"latt": latt, "coord": coord, "occu_logits": occu_logits}

        return latent
