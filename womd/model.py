"""Trajectory predictors.

mtr_lite : agent + polyline (+ optional text) tokens -> transformer encoder -> K mode queries
           cross-attend the scene (transformer decoder) -> K trajectories + scores.
simple   : no attention; masked max-pooling of agents/map/text + MLP heads
           (a stand-in for older pooling-style predictors such as MultiPath).

Language enters as extra tokens (one per WOMD-R category). use_text=False gives the
motion-only model with an identical motion pathway, so teacher/student/baseline differ only
in whether text tokens exist.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from womd.preprocess import AGENT_FEATS, POINT_FEATS, N_MAP_TYPES, AGENT_TYPES


def mlp(i, h, o, drop=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, o))


class Predictor(nn.Module):
    def __init__(self, m, hist_steps, fut_steps, n_text_cats=0, use_text=False):
        super().__init__()
        d, self.K, self.T = m["d_model"], m["n_modes"], fut_steps
        self.arch, self.use_text = m["arch"], use_text and n_text_cats > 0
        self.agent_enc = mlp(hist_steps * AGENT_FEATS, 2 * d, d, m["dropout"])
        self.agent_type = nn.Embedding(AGENT_TYPES, d)
        self.point_enc = mlp(POINT_FEATS, d, d)
        self.poly_out = mlp(d, d, d)
        self.poly_type = nn.Embedding(N_MAP_TYPES, d)
        self.ego_flag = nn.Parameter(torch.zeros(d))
        if self.use_text:
            self.text_proj = mlp(m["text_dim"], d, d, m["dropout"])
            self.text_cat = nn.Embedding(n_text_cats, d)
        if self.arch == "mtr_lite":
            enc = nn.TransformerEncoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                             activation="gelu", norm_first=True)
            self.encoder = nn.TransformerEncoder(enc, m["enc_layers"], enable_nested_tensor=False)
            self.mode_q = nn.Parameter(torch.randn(self.K, d))           # distinct per-mode queries (avoid mode collapse)
            dec = nn.TransformerDecoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                             activation="gelu", norm_first=True)
            self.decoder = nn.TransformerDecoder(dec, m["dec_layers"])
            self.norm = nn.LayerNorm(d)
        else:
            self.fuse = mlp(4 * d if self.use_text else 3 * d, 2 * d, d, m["dropout"])
            self.modes = nn.Linear(d, self.K * d)
        self.traj_head = mlp(d, 2 * d, fut_steps * 2)
        self.score_head = mlp(d, d, 1)
        self.d = d

    # ------------------------------------------------------------------ tokens
    def tokens(self, b, text_dropout=0.0):
        B, A = b["agents"].shape[:2]
        ag = self.agent_enc(b["agents"].flatten(2)) + self.agent_type(b["agent_type"])
        ag = torch.cat([ag[:, :1] + self.ego_flag, ag[:, 1:]], 1)
        pm = b["poly_mask"]
        pt = self.point_enc(b["poly_feat"]).masked_fill(~pm[..., None], -1e4).max(2).values
        pt = self.poly_out(pt) + self.poly_type(b["poly_type"])
        pvalid = pm.any(-1)
        toks, mask = [ag, pt], [b["agent_mask"], pvalid]
        if self.use_text:
            C = b["text"].shape[1]
            tx = self.text_proj(b["text"]) + self.text_cat.weight[None, :C]
            tm = b["text_mask"].bool()
            if self.training and text_dropout > 0:
                keep = torch.rand(B, 1, device=tx.device) >= text_dropout
                tm = tm & keep
            toks.append(tx); mask.append(tm)
        return toks, mask

    @staticmethod
    def _pool(x, m):
        return x.masked_fill(~m[..., None], -1e4).max(1).values * m.any(1, keepdim=True)

    # ------------------------------------------------------------------ forward
    def forward(self, b, text_dropout=0.0):
        toks, masks = self.tokens(b, text_dropout)
        if self.arch == "mtr_lite":
            x = torch.cat(toks, 1)
            valid = torch.cat(masks, 1)
            mem = self.encoder(x, src_key_padding_mask=~valid)
            ego = mem[:, 0]
            q = self.mode_q[None].expand(len(x), -1, -1) + ego[:, None]
            feats = self.norm(self.decoder(q, mem, memory_key_padding_mask=~valid))
        else:
            pooled = [toks[0][:, 0], self._pool(toks[0][:, 1:], masks[0][:, 1:])]
            pooled += [self._pool(t, m) for t, m in zip(toks[1:], masks[1:])]
            ego = self.fuse(torch.cat(pooled, -1))
            feats = self.modes(ego).view(len(ego), self.K, self.d)
        # constant-velocity prior + learned residual (ego frame, 10 Hz): fast, stable convergence
        v = b["agents"][:, 0, -1, 4:6]                                         # current ego velocity
        t = torch.arange(1, self.T + 1, device=v.device, dtype=v.dtype) * 0.1
        cv = t[None, :, None] * v[:, None, :]                                    # (B,T,2)
        traj = cv[:, None] + 5.0 * self.traj_head(feats).view(len(feats), self.K, self.T, 2)
        logp = F.log_softmax(self.score_head(feats).squeeze(-1), -1)
        rep = torch.cat([ego, feats.mean(1)], -1)          # mode-permutation-invariant summary
        return dict(traj=traj, logp=logp, rep=rep)


ARCHS = ["simple", "mtr_lite", "wayformer", "mtr"]


def build(cfg, n_text_cats, use_text, arch=None, anchors=None):
    """arch: simple | mtr_lite | wayformer | mtr  (mtr needs `anchors`: k-means endpoints, see Bundle.anchors)."""
    m = dict(cfg["model"])
    if arch:
        m["arch"] = arch
    P = cfg["preprocess"]
    if m["arch"] == "mtr":
        from womd.sota import MTR
        return MTR(m, P["hist_steps"], P["fut_steps"], n_text_cats, use_text, anchors)
    if m["arch"] == "wayformer":
        from womd.sota import Wayformer
        return Wayformer(m, P["hist_steps"], P["fut_steps"], n_text_cats, use_text)
    return Predictor(m, P["hist_steps"], P["fut_steps"], n_text_cats, use_text)
