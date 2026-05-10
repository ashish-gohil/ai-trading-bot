"""
model_v3.py — StockForecastNet V7
====================================
Multi-Scale Patches + Cross-Asset Attention + Multi-Task Heads

V6 RESULT: 50.56% val acc, uniform attention (1.9-2.2%), 0 backtest trades.
V7 GOAL:   54-58% raw barrier accuracy, 58-63% on filtered confident predictions.

ARCHITECTURE FLOW
─────────────────
INPUT:
  primary: (B, 90, 56)        primary stock daily features
  peers:   (B, K=4, 90, 56)   K peer IT stocks (e.g. INFY/WIPRO/HCL/TECHM)
  market:  (B, 90, 8)         market context (NIFTY, USD/INR, vol proxies)

STEP 1: ReVIN normalize each stream (input-only, no denorm in loss).

STEP 2: Multi-Resolution Decomposition of primary
  short:  last 30 daily candles                    (B, 30, 56)
  medium: 90 days mean-pooled to 30 bars (3-day)   (B, 30, 56)
  long:   expanding-mean trend, sampled at 30 pts  (B, 30, 56)

STEP 3: For each view → CI-Transformer encoder (PatchTST-style):
  PatchEmbed(patch=6, stride=3) → 9 patches per view
  ModernEncoderLayer × 2 (RMSNorm + GeGLU + RoPE + DropPath)
  FeatureAttentionPool over 56 features → (B, 96)

STEP 4: Multi-Scale Fusion (TimeMixer-style):
  gates = softmax(MLP([short; medium; long]))
  fused_self = g_s·short + g_m·medium + g_l·long → (B, 96)

STEP 5: Cross-Asset Attention (NEW vs V6):
  Encode K peer stocks identically → (B, K, 96)
  primary_q attends over peer keys/values → (B, 96)

STEP 6: Market Context: small encoder over market features → (B, 96)

STEP 7: Final fusion: concat(self, cross_asset, market) → MLP → (B, 96)

STEP 8: Multi-Task Heads (all branch from final_context):
  barrier_head: → (B, 3)  triple-barrier logits         [main task, CE loss]
  vol_head:     → (B,)    realised vol (next 5d std)    [aux, MSE loss]
  mag_head:     → (B, 3)  cumulative returns 1d/3d/5d   [aux, MSE loss]

PARAMETER BUDGET (~750K total, 2.9 MB)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Modern Components: RMSNorm, GeGLU, RoPE, DropPath
# ═══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA / Gemma style).

    Faster and more numerically stable than LayerNorm:
      - No mean centering (just normalize by RMS magnitude)
      - One affine parameter (scale only, no bias)
    Empirically matches or beats LayerNorm in transformers.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class GeGLU(nn.Module):
    """Gated GELU FFN (PaLM / Gemini style).

    Standard GELU FFN: Linear → GELU → Linear
    GeGLU instead:     Linear (to 2× width) → GELU(half) * other_half → Linear
    Empirically gives ~1% accuracy improvement at same parameter budget.
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_in    = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_out   = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.w_in(x).chunk(2, dim=-1)
        return self.dropout(self.w_out(F.gelu(gate) * value))


class DropPath(nn.Module):
    """Stochastic Depth: randomly drop entire residual branches during training.

    Strong regulariser used in Swin, ConvNeXt, ViT, modern LLMs.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Sample 0/1 per batch element; broadcast across seq + features
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Helper for RoPE: rotate the second half of dims into the first half."""
    half   = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """Apply Rotary Position Embedding to query and key tensors.

    RoPE encodes position via rotation in 2D subspaces — generalises better
    than learned positional encodings. Used in LLaMA / GPT-NeoX / Gemma.
    """
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def build_rope_cache(seq_len: int, dim: int, device, base: float = 10000.0):
    """Pre-compute cos/sin tables for RoPE (broadcastable to attention tensor)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t        = torch.arange(seq_len, device=device).float()
    freqs    = torch.einsum("i,j->ij", t, inv_freq)
    emb      = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ReVIN — input-only normalization (no denorm in training loss path)
# ═══════════════════════════════════════════════════════════════════════════════

class ReVIN(nn.Module):
    def __init__(self, n_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps    = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones (1, 1, n_features))
            self.beta  = nn.Parameter(torch.zeros(1, 1, n_features))

    def normalize(self, x: torch.Tensor):
        mean = x.mean(dim=1, keepdim=True)
        std  = x.std (dim=1, keepdim=True) + self.eps
        x_n  = (x - mean) / std
        if self.affine:
            x_n = x_n * self.gamma + self.beta
        return x_n, (mean, std)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Multi-Resolution View Builder
# ═══════════════════════════════════════════════════════════════════════════════

class MultiResolutionView(nn.Module):
    """Build short/medium/long views from a single 90-day input.

    All three views have the SAME sequence length (30) so they share
    downstream encoder architecture without modification.

    short:  last 30 daily candles (recent momentum)
    medium: 90 days → 30 bars (mean every 3 days) (intermediate trend)
    long:   expanding-mean trend, 30 sample pts (regime/long-term context)
    """
    def __init__(self, seq_len: int = 90, n_target: int = 30):
        super().__init__()
        assert seq_len % n_target == 0, \
            f"seq_len {seq_len} must be divisible by n_target {n_target}"
        self.seq_len     = seq_len
        self.n_target    = n_target
        self.pool_factor = seq_len // n_target  # 3

    def forward(self, x: torch.Tensor):
        # x: (B, seq_len, C)
        B, T, C = x.shape
        assert T == self.seq_len

        # SHORT — last 30 days
        short = x[:, -self.n_target:, :]  # (B, 30, C)

        # MEDIUM — average every 3 consecutive days
        medium = x.reshape(B, self.n_target, self.pool_factor, C).mean(dim=2)

        # LONG — expanding cumulative mean, sampled at 30 evenly-spaced points
        # Captures slow-moving regime / trend component
        cumsum = torch.cumsum(x, dim=1)
        denom  = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        trend  = cumsum / denom
        idx    = torch.linspace(0, T - 1, self.n_target, device=x.device).long()
        long_v = trend[:, idx, :]

        return short, medium, long_v


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Patch Embedding (Channel Independent)
# ═══════════════════════════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """Patches each feature's 30-day series into 6-day patches with stride 3."""
    def __init__(self, seq_len: int = 30, patch_size: int = 6, stride: int = 3,
                 d_model: int = 96, dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride     = stride
        self.n_patches  = (seq_len - patch_size) // stride + 1  # = 9
        self.proj       = nn.Linear(patch_size, d_model)
        self.norm       = RMSNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*C, seq_len)
        patches = x.unfold(1, self.patch_size, self.stride)
        return self.dropout(self.norm(self.proj(patches)))


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Modern Transformer Block (RMSNorm + GeGLU + RoPE + DropPath)
# ═══════════════════════════════════════════════════════════════════════════════

class ModernEncoderLayer(nn.Module):
    """Pre-LN block with all 2024 SOTA tweaks combined."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads

        self.norm_attn = RMSNorm(d_model)
        self.q_proj    = nn.Linear(d_model, d_model, bias=False)
        self.k_proj    = nn.Linear(d_model, d_model, bias=False)
        self.v_proj    = nn.Linear(d_model, d_model, bias=False)
        self.o_proj    = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.norm_ffn = RMSNorm(d_model)
        self.ffn      = GeGLU(d_model, d_ff, dropout=dropout)

        self.drop_path = DropPath(drop_prob=drop_path)

    def _self_attn(self, x: torch.Tensor, rope_cos, rope_sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if rope_cos is not None:
            q, k = apply_rope(q, k, rope_cos, rope_sin)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, self.d_model)
        return self.o_proj(out)

    def forward(self, x: torch.Tensor, rope_cos=None, rope_sin=None):
        x = x + self.drop_path(self._self_attn(self.norm_attn(x), rope_cos, rope_sin))
        x = x + self.drop_path(self.ffn(self.norm_ffn(x)))
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Single-View Encoder (used 3× per stock for short/medium/long)
# ═══════════════════════════════════════════════════════════════════════════════

class SingleViewEncoder(nn.Module):
    """Encode one resolution view of one stock into a (B, d_model) embedding.

    Pipeline:
      x (B, 30, C) → CI reshape (B*C, 30)
                  → patch embed (B*C, 9, 96)
                  → 2× modern transformer (B*C, 9, 96)
                  → mean pool patches (B*C, 96)
                  → reshape (B, C, 96)
                  → feature attention pool → (B, 96)
    """
    def __init__(self, n_features: int, seq_len: int = 30, patch_size: int = 6,
                 stride: int = 3, d_model: int = 96, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 192, dropout: float = 0.1,
                 drop_path: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.seq_len    = seq_len
        self.d_model    = d_model

        self.patch_embed = PatchEmbedding(seq_len, patch_size, stride, d_model, dropout)
        self.n_patches   = self.patch_embed.n_patches

        # Pre-compute RoPE cache; register as buffers so .to(device) moves them
        cos, sin = build_rope_cache(self.n_patches, d_model // n_heads,
                                     device=torch.device("cpu"))
        self.register_buffer("rope_cos", cos.unsqueeze(0).unsqueeze(0))
        self.register_buffer("rope_sin", sin.unsqueeze(0).unsqueeze(0))

        self.layers = nn.ModuleList([
            ModernEncoderLayer(d_model, n_heads, d_ff, dropout, drop_path)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)

        # Feature attention pool (V6's contribution, kept)
        self.feat_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape

        # CI reshape: (B, T, C) → (B*C, T)
        x_ci = x.transpose(1, 2).reshape(B * C, T)

        # Patch embed → (B*C, n_patches, d_model)
        z = self.patch_embed(x_ci)

        # Encoder layers with RoPE
        for layer in self.layers:
            z = layer(z, self.rope_cos, self.rope_sin)
        z = self.norm(z)

        # Mean pool patches → (B*C, d_model)
        z = z.mean(dim=1)

        # Reshape → (B, C, d_model)
        per_feat = z.reshape(B, C, self.d_model)

        # Feature attention pool
        scores  = self.feat_scorer(per_feat).squeeze(-1)        # (B, C)
        weights = F.softmax(scores, dim=-1)                     # (B, C)
        pooled  = (per_feat * weights.unsqueeze(-1)).sum(dim=1) # (B, d_model)

        return pooled, weights


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Multi-Scale Fusion (TimeMixer-inspired)
# ═══════════════════════════════════════════════════════════════════════════════

class MultiScaleFusion(nn.Module):
    """Learn how to weight short/medium/long views.

    gates = softmax(MLP([short ; medium ; long]))
    fused = g_s·short + g_m·medium + g_l·long
    """
    def __init__(self, d_model: int = 96):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, short_emb, medium_emb, long_emb):
        concat = torch.cat([short_emb, medium_emb, long_emb], dim=-1)
        gates  = F.softmax(self.gate_net(concat), dim=-1)  # (B, 3)
        g_s    = gates[:, 0:1]
        g_m    = gates[:, 1:2]
        g_l    = gates[:, 2:3]
        fused  = g_s * short_emb + g_m * medium_emb + g_l * long_emb
        return fused, gates


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Cross-Asset Attention (NEW vs V6)
# ═══════════════════════════════════════════════════════════════════════════════

class CrossAssetAttention(nn.Module):
    """Primary stock embedding attends over peer stock embeddings.

    Inspired by the observation that IT stocks correlate at r=0.85+.
    V6 wasted this — V7 USES it: the model has K perspectives on the same event.
    """
    def __init__(self, d_model: int = 96, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm     = RMSNorm(d_model)
        self.attn     = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.out_norm = RMSNorm(d_model)
        self.ffn      = GeGLU(d_model, d_model * 2, dropout=dropout)

    def forward(self, primary_emb, peer_embs):
        """
        primary_emb: (B, d_model)
        peer_embs:   (B, K, d_model)
        Returns:     (B, d_model)
        """
        q  = self.norm(primary_emb).unsqueeze(1)   # (B, 1, d_model)
        kv = self.norm(peer_embs)                  # (B, K, d_model)

        attended, _ = self.attn(q, kv, kv)
        attended    = attended.squeeze(1)          # (B, d_model)

        out = primary_emb + attended
        out = out + self.ffn(self.out_norm(out))
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Market Context Encoder
# ═══════════════════════════════════════════════════════════════════════════════

class MarketEncoder(nn.Module):
    """Encode market context features (NIFTY, USD/INR, vol proxies) → (B, 96).

    Smaller model since market features are fewer (~8). Just a 1-layer
    transformer over the 90-day market series with mean pooling.
    """
    def __init__(self, n_market_features: int = 8, seq_len: int = 90,
                 d_model: int = 96, dropout: float = 0.1):
        super().__init__()
        self.proj     = nn.Linear(n_market_features, d_model)
        self.norm     = RMSNorm(d_model)
        self.layer    = ModernEncoderLayer(d_model, 4, d_model * 2, dropout, 0.0)
        self.out_norm = RMSNorm(d_model)

    def forward(self, market: torch.Tensor):
        # market: (B, T, M)
        z = self.norm(self.proj(market))
        z = self.layer(z)
        z = self.out_norm(z)
        return z.mean(dim=1)


# ═══════════════════════════════════════════════════════════════════════════════
# 10. StockForecastNet V7 — full model
# ═══════════════════════════════════════════════════════════════════════════════

class StockForecastNetV7(nn.Module):
    """V7: multi-scale + cross-asset + multi-task.

    Returns dict:
      barrier_logits: (B, 3)  — triple-barrier classification logits
      vol_pred:       (B,)    — predicted realised volatility (auxiliary)
      mag_pred:       (B, H)  — predicted cumulative returns at H horizons
      revin_stats:    (mean, std) — for inference-time denorm
    """
    def __init__(
        self,
        n_features:        int   = 56,
        seq_len:           int   = 90,
        n_horizons:        int   = 3,
        n_classes:         int   = 3,
        n_peers:           int   = 4,
        n_market_features: int   = 8,
        d_model:           int   = 96,
        n_heads:           int   = 4,
        n_layers:          int   = 2,
        d_ff:              int   = 192,
        patch_size:        int   = 6,
        stride:            int   = 3,
        view_seq_len:      int   = 30,
        dropout:           float = 0.1,
        drop_path:         float = 0.1,
    ):
        super().__init__()
        self.n_features        = n_features
        self.seq_len           = seq_len
        self.n_horizons        = n_horizons
        self.n_classes         = n_classes
        self.n_peers           = n_peers
        self.n_market_features = n_market_features
        self.d_model           = d_model

        self.revin     = ReVIN(n_features=n_features, affine=True)
        self.multi_res = MultiResolutionView(seq_len=seq_len, n_target=view_seq_len)

        # 3 view encoders (used both for primary and peers via parameter sharing)
        enc_kwargs = dict(
            n_features=n_features, seq_len=view_seq_len,
            patch_size=patch_size, stride=stride,
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
            dropout=dropout, drop_path=drop_path,
        )
        self.short_encoder  = SingleViewEncoder(**enc_kwargs)
        self.medium_encoder = SingleViewEncoder(**enc_kwargs)
        self.long_encoder   = SingleViewEncoder(**enc_kwargs)

        self.scale_fusion   = MultiScaleFusion(d_model=d_model)
        self.cross_asset    = CrossAssetAttention(d_model, n_heads, dropout)
        self.market_encoder = MarketEncoder(
            n_market_features=n_market_features, seq_len=seq_len,
            d_model=d_model, dropout=dropout,
        )

        # Final fusion: [self ; cross_asset ; market] → (B, d_model)
        self.final_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            RMSNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        # Multi-task heads
        self.barrier_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        self.mag_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, n_horizons),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── helper: encode one stock at all 3 resolutions, fuse them ──
    def _encode_stock(self, x: torch.Tensor):
        x_norm, revin_stats = self.revin.normalize(x)
        short, medium, long_v = self.multi_res(x_norm)

        short_emb,  _ = self.short_encoder (short)
        medium_emb, _ = self.medium_encoder(medium)
        long_emb,   _ = self.long_encoder  (long_v)

        fused, _ = self.scale_fusion(short_emb, medium_emb, long_emb)
        return fused, revin_stats

    def forward(
        self,
        primary: torch.Tensor,             # (B, T, C)
        peers:   torch.Tensor = None,      # (B, K, T, C) or None
        market:  torch.Tensor = None,      # (B, T, M) or None
    ) -> dict:
        B, T, C = primary.shape

        # 1. Encode primary stock at all 3 resolutions
        primary_emb, revin_stats = self._encode_stock(primary)

        # 2. Encode peers (param-shared with primary encoder)
        if peers is None or self.n_peers == 0:
            cross_asset_emb = primary_emb
        else:
            B_, K, T_, C_ = peers.shape
            assert K == self.n_peers
            peers_flat        = peers.reshape(B * K, T_, C_)
            peer_emb_flat, _  = self._encode_stock(peers_flat)
            peer_embs         = peer_emb_flat.reshape(B, K, self.d_model)
            cross_asset_emb   = self.cross_asset(primary_emb, peer_embs)

        # 3. Encode market
        if market is None:
            market_emb = torch.zeros(B, self.d_model, device=primary.device)
        else:
            market_emb = self.market_encoder(market)

        # 4. Final fusion
        concat        = torch.cat([primary_emb, cross_asset_emb, market_emb], dim=-1)
        final_context = self.final_fusion(concat)

        # 5. Multi-task heads
        return {
            "barrier_logits": self.barrier_head(final_context),
            "vol_pred":       self.vol_head(final_context).squeeze(-1),
            "mag_pred":       self.mag_head(final_context),
            "revin_stats":    revin_stats,
        }

    def get_config(self) -> dict:
        return {
            "n_features":        self.n_features,
            "seq_len":           self.seq_len,
            "n_horizons":        self.n_horizons,
            "n_classes":         self.n_classes,
            "n_peers":           self.n_peers,
            "n_market_features": self.n_market_features,
            "d_model":           self.d_model,
        }

    def count_parameters(self) -> dict:
        def n(m): return sum(p.numel() for p in m.parameters())
        total = n(self)
        return {
            "revin":          n(self.revin),
            "short_encoder":  n(self.short_encoder),
            "medium_encoder": n(self.medium_encoder),
            "long_encoder":   n(self.long_encoder),
            "scale_fusion":   n(self.scale_fusion),
            "cross_asset":    n(self.cross_asset),
            "market_encoder": n(self.market_encoder),
            "final_fusion":   n(self.final_fusion),
            "barrier_head":   n(self.barrier_head),
            "vol_head":       n(self.vol_head),
            "mag_head":       n(self.mag_head),
            "total":          total,
            "size_mb":        round(total * 4 / 1024 / 1024, 3),
        }

    def __repr__(self):
        total = sum(p.numel() for p in self.parameters())
        return (
            f"StockForecastNetV7("
            f"features={self.n_features}, seq={self.seq_len}, "
            f"d_model={self.d_model}, peers={self.n_peers}, "
            f"params={total:,}, {total*4/1024/1024:.2f}MB)"
        )


# ── alias for backwards compatibility ─────────────────────────────────────────
StockForecastNet = StockForecastNetV7