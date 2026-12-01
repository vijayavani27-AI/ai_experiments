"""GPT backbone with an optional frozen-table reader (Engram block + gated logit fusion)."""
import math, torch, torch.nn as nn, torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.h = h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class Engram(nn.Module):
    """Reads the table candidates into the residual stream.

    For each channel c, m_c = sum_k w_k E[id_k] (w = normalised candidate scores, E = the tied token
    embedding). The block mixes channels with position-dependent weights a_c(h) and adds a gated
    projection to the residual stream."""

    def __init__(self, d, C):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.mix = nn.Linear(d + C, C)
        self.gate = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)
        self.featp = nn.Linear(C, d)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, x, E, ids, score, feat, slices):
        B, T, D = x.shape
        h = self.ln(x)
        a = torch.softmax(self.mix(torch.cat([h, feat], -1)), -1)            # [B,T,C]
        m = 0
        for ci, (s, e) in enumerate(slices):
            w = score[..., s:e]
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
            kk = e - s
            emb = F.embedding_bag(ids[..., s:e].reshape(-1, kk), E, mode="sum",
                                  per_sample_weights=w.reshape(-1, kk)).view(B, T, D)
            m = m + a[..., ci:ci + 1] * emb
        return x + torch.sigmoid(self.gate(h)) * self.proj(m) + self.featp(feat) * 0.1


class LM(nn.Module):
    def __init__(self, V=4096, d=128, L=4, h=4, T=256, tables=False, n_channels=0, slices=None,
                 engram_layer=None):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.lnf = nn.LayerNorm(d)
        self.tables = tables
        self.engram_layer = engram_layer if engram_layer is not None else L // 2
        if tables:
            self.slices = slices
            self.engram = Engram(d, n_channels)
            self.lgate = nn.Linear(d + n_channels, n_channels)
            nn.init.zeros_(self.lgate.weight); nn.init.constant_(self.lgate.bias, 0.2)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * L))
            nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, x, tabs=None):
        """Returns the final hidden state (pre-LN, 'raw') of every position."""
        B, T = x.shape
        z = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for i, b in enumerate(self.blocks):
            z = b(z)
            if self.tables and i == self.engram_layer - 1:
                ids, score, feat = tabs
                z = self.engram(z, self.tok.weight, ids, score, feat, self.slices)
        return z

    def logits_from_hidden(self, z, tabs=None):
        h = self.lnf(z)
        logits = h @ self.tok.weight.t()
        if self.tables:
            ids, score, feat = tabs
            g = self.lgate(torch.cat([h, feat], -1))                         # [B,T,C]
            gw = torch.cat([g[..., ci:ci + 1].expand(-1, -1, e - s) for ci, (s, e) in enumerate(self.slices)], -1)
            logits = logits.scatter_add(-1, ids, gw * score)
        return logits

    def forward(self, x, tabs=None):
        return self.logits_from_hidden(self.hidden(x, tabs), tabs)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
