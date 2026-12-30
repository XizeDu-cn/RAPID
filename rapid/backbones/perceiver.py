"""Optional cross-attention Perceiver prior backbone (RapidPerceiver) for RAPID.

Preserves exact state_dict compatibility with released Perceiver checkpoints while
running cleanly on both CUDA and CPU via PyTorch scaled_dot_product_attention.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import NMF

LOG_THETA_MAX = 15.0


class Attention(nn.Module):
    """Multi-head scaled dot-product attention with QK-norm and optional null sink key/value."""

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_dim: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        null_kv: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        kv_dim = kv_dim or dim
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(kv_dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(kv_dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.null_kv = null_kv
        if null_kv:
            self.null_k = nn.Parameter(torch.randn(heads, self.head_dim) * 0.02)
            self.null_v = nn.Parameter(torch.zeros(heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx = x if context is None else context
        B, S, _ = ctx.shape
        H, hd = self.heads, self.head_dim
        q = self.to_q(x)
        Bq, N, _ = q.shape
        q = q.view(Bq, N, H, hd).transpose(1, 2)
        k = self.to_k(ctx).view(B, S, H, hd).transpose(1, 2)
        v = self.to_v(ctx).view(B, S, H, hd).transpose(1, 2)
        if self.null_kv:
            k = torch.cat([self.null_k.to(k.dtype)[None, :, None, :].expand(B, H, 1, hd), k], dim=2)
            v = torch.cat([self.null_v.to(v.dtype)[None, :, None, :].expand(B, H, 1, hd), v], dim=2)
            if key_mask is not None:
                key_mask = torch.cat([key_mask.new_ones(B, 1), key_mask], dim=1)
            if attn_bias is not None:
                attn_bias = F.pad(attn_bias, (1, 0))
        q = self.q_norm(q)
        k = self.k_norm(k)
        if Bq != B:
            q = q.expand(B, H, N, hd)
        mask = key_mask[:, None, None, :] if key_mask is not None else None
        if attn_bias is not None:
            bias = attn_bias.to(q.dtype)
            if mask is not None:
                bias = bias.masked_fill(~mask, float("-inf"))
            mask = bias
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, self.dim))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0, out_dim: int | None = None) -> None:
        super().__init__()
        hidden = 8 * ((int(2 * mult * dim / 3) + 7) // 8)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, out_dim or dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SelfBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_mult: float = 4.0, qk_norm: bool = False) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, qk_norm=qk_norm)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, mlp_mult)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_mask=key_mask)
        return x + self.mlp(self.ln2(x))


class CrossBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        kv_dim: int | None = None,
        mlp_mult: float = 4.0,
        qk_norm: bool = False,
        null_kv: bool = False,
        mlp: bool = True,
    ) -> None:
        super().__init__()
        kv_dim = kv_dim or dim
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(kv_dim)
        self.attn = Attention(dim, heads, kv_dim=kv_dim, qk_norm=qk_norm, null_kv=null_kv)
        self.ln2 = nn.LayerNorm(dim) if mlp else None
        self.mlp = SwiGLU(dim, mlp_mult) if mlp else None

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_q(x), self.ln_kv(ctx), key_mask=key_mask, attn_bias=attn_bias)
        if self.mlp is not None and self.ln2 is not None:
            x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        mlp_mult: float = 4.0,
        qk_norm: bool = False,
        final_norm: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([SelfBlock(dim, heads, mlp_mult, qk_norm) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim) if final_norm and depth > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        for b in self.blocks:
            x = b(x, key_mask=key_mask)
        return self.norm(x)


class ValueEmbed(nn.Module):
    def __init__(self, dim: int, mode: str = "mlp", n_bins: int = 16) -> None:
        super().__init__()
        self.mode = mode
        if mode == "mlp":
            self.net = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
        elif mode == "softbin":
            self.logits = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, n_bins))
            self.bins = nn.Parameter(torch.randn(n_bins, dim) * 0.02)
        else:
            raise ValueError(mode)

    def forward(self, val: torch.Tensor, lib: torch.Tensor) -> torch.Tensor:
        f = torch.stack([torch.log1p(val), torch.log1p(1e4 * val / lib.clamp(min=1.0)[:, None])], dim=-1)
        if self.mode == "mlp":
            return self.net(f)
        return torch.softmax(self.logits(f), dim=-1) @ self.bins


class LatentRecipe(nn.Module):
    def __init__(self, layout: list[tuple[str, int, int]], sigma_max: float = 0.0, noise_frac: float = 0.0, token_drop: float = 0.0) -> None:
        super().__init__()
        self.layout = [tuple(x) for x in layout]
        self.sigma_max, self.noise_frac, self.token_drop = float(sigma_max), float(noise_frac), float(token_drop)
        self.mask_vecs = nn.ParameterList([nn.Parameter(torch.zeros(w)) for _, _, w in self.layout])

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return z_flat
        B = z_flat.shape[0]
        if self.sigma_max > 0 and self.noise_frac > 0:
            sel = (torch.rand(B, 1, device=z_flat.device) < self.noise_frac).to(z_flat.dtype)
            sigma = torch.rand(B, 1, device=z_flat.device, dtype=z_flat.dtype) * self.sigma_max
            z_flat = z_flat + sel * sigma * torch.randn_like(z_flat)
        if self.token_drop > 0:
            parts, o = [], 0
            for (_, n, w), mv in zip(self.layout, self.mask_vecs):
                p = z_flat[:, o : o + n * w].reshape(B, n, w)
                o += n * w
                drop = torch.rand(B, n, 1, device=p.device) < self.token_drop
                parts.append(torch.where(drop, mv.to(p.dtype).expand_as(p), p).reshape(B, -1))
            z_flat = torch.cat(parts, dim=1)
        return z_flat


def _init_weights(module: nn.Module, std: float = 0.02) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=std, a=-2 * std, b=2 * std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=std)
        elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def _scale_residual_projections(module: nn.Module, n_residual: int) -> None:
    factor = 1.0 / math.sqrt(max(2 * n_residual, 1))
    for m in module.modules():
        if isinstance(m, Attention):
            m.proj.weight.data.mul_(factor)
        elif isinstance(m, SwiGLU):
            m.w3.weight.data.mul_(factor)


def dense_to_padded(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = y > 0
    cnt = nz.sum(dim=1)
    L = max(int(cnt.max()), 1)
    order = torch.argsort((~nz).to(torch.int32), dim=1, stable=True)[:, :L]
    mask = torch.arange(L, device=y.device)[None, :] < cnt[:, None]
    idx = torch.where(mask, order, torch.full_like(order, -1))
    val = torch.gather(y, 1, order) * mask
    return idx, val, mask


def nmf_program_logw(y_csr: sp.spmatrix | np.ndarray, n_tokens: int = 16, seed: int = 2026) -> torch.Tensor:
    """Compute gene-by-token NMF log-weight attention prior from observed training counts."""
    mat = y_csr.tocsr().astype(np.float64) if sp.issparse(y_csr) else sp.csr_matrix(y_csr, dtype=np.float64)
    row_sums = np.maximum(np.asarray(mat.sum(axis=1)).ravel(), 1.0)
    norm = sp.diags(1e4 / row_sums) @ mat
    norm = norm.tocsr()
    norm.data = np.log1p(norm.data)
    nmf = NMF(n_components=n_tokens, init="nndsvd", max_iter=200, random_state=seed)
    nmf.fit(norm)
    H = np.maximum(nmf.components_.T, 1e-8)  # (G, M)
    H = H / H.sum(axis=1, keepdims=True)
    return torch.tensor(np.log(H), dtype=torch.float32)


class RapidPerceiver(nn.Module):
    """Token-sparse cross-attention Perceiver backbone outputting (log m, log theta)."""

    def __init__(
        self,
        n_genes: int,
        n_tokens: int = 16,
        token_dim: int = 8,
        dim: int = 128,
        heads: int = 4,
        enc_depth: int = 2,
        dec_depth: int = 2,
        mlp_mult: float = 4.0,
        qk_norm: bool = True,
        value_mode: str = "mlp",
        decode_chunk: int = 4096,
        decode_checkpoint: bool = False,
        program_logw: torch.Tensor | None = None,
        sigma_max: float = 0.5,
        noise_frac: float = 0.5,
        token_drop: float = 0.05,
        theta_eb: bool = True,
        enc_ctx: str = "Lp",
    ) -> None:
        super().__init__()
        if enc_ctx not in ("Lp", "p"):
            raise ValueError(f"enc_ctx must be 'Lp' or 'p', got {enc_ctx!r}")
        self.theta_eb, self.enc_ctx = bool(theta_eb), enc_ctx
        d, H, M, c = int(dim), int(heads), int(n_tokens), int(token_dim)
        self.n_features, self.d, self.M, self.c = int(n_genes), d, M, c
        self.gene_emb = nn.Embedding(n_genes, d)
        self.value_emb = ValueEmbed(d, value_mode)
        self.ctx_emb = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.queries = nn.Parameter(torch.randn(M, d) * 0.02)
        self.enc_cross = CrossBlock(d, H, mlp_mult=mlp_mult, qk_norm=qk_norm, null_kv=True)
        self.enc_tf = Transformer(d, enc_depth, H, mlp_mult, qk_norm)
        self.to_mu = nn.Linear(d, c)
        self.to_logvar = nn.Linear(d + 2, c)
        self.recipe = LatentRecipe([("tokens", M, c)], sigma_max=sigma_max, noise_frac=noise_frac, token_drop=token_drop)
        self.from_lat = nn.Linear(c, d)
        self.dec_pos = nn.Parameter(torch.randn(M, d) * 0.02)
        self.dec_tf = Transformer(d, dec_depth, H, mlp_mult, qk_norm)
        self.gene_q = nn.Linear(d, d)
        self.dec_cross = CrossBlock(d, H, mlp_mult=mlp_mult, qk_norm=qk_norm, null_kv=False)
        self.head_ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self.feature_bias = nn.Parameter(torch.zeros(n_genes))
        self.log_theta = nn.Parameter(torch.zeros(n_genes))
        self.decode_chunk = int(decode_chunk)
        self.decode_ckpt = bool(decode_checkpoint)
        if program_logw is not None:
            self.register_buffer("program_logw", program_logw.float())
            self.program_alpha = nn.Parameter(torch.full((M,), 0.5))
        else:
            self.program_logw = None
        _init_weights(self)
        if self.theta_eb:
            self.theta_head = nn.Linear(d, 1)
            nn.init.zeros_(self.theta_head.weight)
            nn.init.zeros_(self.theta_head.bias)
        _scale_residual_projections(self, enc_depth + dec_depth + 2)

    def output_bias_init(self, log_freq: torch.Tensor) -> None:
        with torch.no_grad():
            self.feature_bias.copy_((log_freq - log_freq.mean()).to(self.feature_bias.dtype))

    def encode(self, y: torch.Tensor, log_p: torch.Tensor, log_L: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx, val, mask = dense_to_padded(y)
        B = idx.shape[0]
        gi = idx.clamp(min=0)
        tok = self.gene_emb(gi) + self.value_emb(val.float(), y.sum(dim=1).float())
        if self.enc_ctx == "p":
            log_L = torch.zeros_like(log_L)
        ctx = torch.stack([log_p, log_L], dim=1).float()
        keys = torch.cat([self.ctx_emb(ctx)[:, None], tok], dim=1)
        key_mask = torch.cat([mask.new_ones(B, 1), mask], dim=1)
        bias = None
        if self.program_logw is not None:
            pw = self.program_logw[gi].permute(0, 2, 1)
            bias = F.pad(F.softplus(self.program_alpha)[None, :, None] * pw, (1, 0))[:, None]
        x = self.enc_cross(self.queries[None].expand(B, -1, -1), keys, key_mask=key_mask, attn_bias=bias)
        x = self.enc_tf(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            mu = self.to_mu(xf)
            logvar = self.to_logvar(torch.cat([xf, ctx[:, None].expand(B, self.M, 2)], dim=-1)).clamp(-30.0, 20.0)
        return mu.reshape(B, -1), logvar.reshape(B, -1)

    def _dec_chunk(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.dec_cross(q[None], x)
        with torch.autocast(device_type=h.device.type, enabled=False):
            hn = self.head_ln(h.float())
            if self.theta_eb:
                return self.head(hn).squeeze(-1), self.theta_head(hn).squeeze(-1)
            return self.head(hn).squeeze(-1)

    def decode(
        self,
        z: torch.Tensor,
        log_L: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        lead = z.shape[:-1]
        zf = z.reshape(-1, self.M, self.c)
        x = self.dec_tf(self.from_lat(zf) + self.dec_pos)
        qg = self.gene_q(self.gene_emb.weight)
        parts = [self._dec_chunk(qg[s : s + self.decode_chunk], x) for s in range(0, self.n_features, self.decode_chunk)]
        h_theta = None
        if self.theta_eb:
            h_theta = torch.cat([p_[1] for p_ in parts], dim=1).float().reshape(lead + (self.n_features,))  # type: ignore[index]
            logits = torch.cat([p_[0] for p_ in parts], dim=1).float() + self.feature_bias  # type: ignore[index]
        else:
            logits = torch.cat(parts, dim=1).float() + self.feature_bias  # type: ignore[arg-type]
        log_m = (F.log_softmax(logits, dim=-1) + log_L.reshape(-1, 1).float()).reshape(lead + (self.n_features,))
        if self.theta_eb and h_theta is not None:
            log_theta = (self.log_theta + h_theta).clamp(max=LOG_THETA_MAX)
        else:
            log_theta = self.log_theta.clamp(max=LOG_THETA_MAX).expand_as(log_m)
        return log_m, log_theta, h_theta

    def forward(
        self,
        y: torch.Tensor,
        log_p: torch.Tensor,
        log_L: torch.Tensor,
        sample: bool = True,
        log_L_dec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        mu, logvar = self.encode(y, log_p, log_L)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        log_m, log_theta, h_theta = self.decode(self.recipe(z), log_L if log_L_dec is None else log_L_dec)
        return dict(mu=mu, logvar=logvar, z=z, log_m=log_m, log_theta=log_theta, h_theta=h_theta)
