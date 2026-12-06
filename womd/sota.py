"""Re-implementations (reduced scale) of two state-of-the-art WOMD forecasters, plugged into the same
token interface as `Predictor`, so language tokens, the stacking-leak ladder and distillation apply unchanged.

MTR  (Shi et al., NeurIPS 2022; basis of MTR++ / ModeSeq-era methods)
     - scene encoder: transformer over agent + polyline (+ text) tokens
     - 64 intention queries anchored on k-means clusters of training endpoints
     - decoder layers refine trajectories iteratively: each layer predicts all 64 trajectories and the
       next layer's queries are updated from the predicted endpoints (dynamic queries)
     - training: the positive query is the anchor nearest the ground-truth endpoint (no WTA over
       predictions); CE over 64 queries + regression of the positive query, summed over layers
     - inference: endpoint NMS keeps 6 diverse, high-scoring modes
     Not included: dense future prediction of other agents, local map-polyline selection per query,
     multi-agent symmetric modelling (MTR++), ensembling.

Wayformer (Nayakanti et al., ICRA 2023; Waymo)
     - early fusion: every agent at every history step is its own token (+ map + text tokens)
     - Perceiver-style latent query encoder: L latents cross-attend all inputs, then self-attend
     - K learned mode queries decode from the latents
     Not included: GMM outputs + trajectory aggregation/ensembling, factorized attention variants.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from womd.model import Predictor, mlp
from womd.preprocess import AGENT_FEATS


def _posenc(xy, d):
    """Sinusoidal encoding of 2-D points (…,2) -> (…,d)."""
    n = d // 4
    freq = torch.exp(torch.arange(n, device=xy.device, dtype=xy.dtype) * (-torch.log(torch.tensor(1000.0)) / n))
    a = xy[..., :, None] * freq / 10.0                                    # (…,2,n)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)                 # (…,4n)


def _cv(b, T):
    v = b["agents"][:, 0, -1, 4:6]
    t = torch.arange(1, T + 1, device=v.device, dtype=v.dtype) * 0.1
    return t[None, :, None] * v[:, None, :]                               # (B,T,2)


class MTR(Predictor):
    def __init__(self, m, hist_steps, fut_steps, n_text_cats=0, use_text=False, anchors=None):
        m = dict(m, arch="mtr_lite")
        super().__init__(m, hist_steps, fut_steps, n_text_cats, use_text)
        d = self.d
        del self.mode_q, self.decoder, self.norm, self.traj_head, self.score_head
        self.arch = "mtr"
        self.n_anchor = m.get("n_anchors", 64)
        self.nms = m.get("nms_thresh", 2.5)
        self.register_buffer("anchors", torch.zeros(self.n_anchor, 2) if anchors is None else
                             torch.as_tensor(anchors, dtype=torch.float32))
        self.q_embed = mlp(d, d, d)
        self.dyn_embed = mlp(d, d, d)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                                                activation="gelu", norm_first=True)
                                     for _ in range(m["dec_layers"])])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in self.layers])
        self.traj_heads = nn.ModuleList([mlp(d, 2 * d, fut_steps * 2) for _ in self.layers])
        self.score_heads = nn.ModuleList([mlp(d, d, 1) for _ in self.layers])

    def forward(self, b, text_dropout=0.0):
        toks, masks = self.tokens(b, text_dropout)
        x, valid = torch.cat(toks, 1), torch.cat(masks, 1)
        mem = self.encoder(x, src_key_padding_mask=~valid)
        ego = mem[:, 0]
        B = len(x)
        q = self.q_embed(_posenc(self.anchors, self.d))[None].expand(B, -1, -1) + ego[:, None]
        cv = _cv(b, self.T)[:, None]
        outs = []
        for layer, norm, th, sh in zip(self.layers, self.norms, self.traj_heads, self.score_heads):
            q = norm(layer(q, mem, memory_key_padding_mask=~valid))
            traj = cv + 5.0 * th(q).view(B, self.n_anchor, self.T, 2)
            logit = sh(q).squeeze(-1)
            outs.append((traj, logit))
            q = q + self.dyn_embed(_posenc(traj[:, :, -1].detach(), self.d))      # dynamic query from endpoint
        traj, logit = outs[-1]
        rep = torch.cat([ego, q.mean(1)], -1)
        if self.training:
            return dict(traj=traj, logp=F.log_softmax(logit, -1), rep=rep, layers=outs)
        sel_traj, sel_logp = self._nms(traj, logit)
        return dict(traj=sel_traj, logp=sel_logp, rep=rep)

    def _nms(self, traj, logit):
        """Greedy endpoint NMS -> K modes (fills with the next best if fewer survive)."""
        B, K = len(traj), self.K
        order = logit.argsort(-1, descending=True).cpu().numpy()
        far = (torch.cdist(traj[:, :, -1].float(), traj[:, :, -1].float()) > self.nms).cpu().numpy()  # (B,N,N)
        keep = []
        for i in range(B):
            chosen = []
            for j in order[i]:
                if all(far[i, j, c] for c in chosen):
                    chosen.append(j)
                    if len(chosen) == K:
                        break
            chosen += [j for j in order[i] if j not in chosen][:K - len(chosen)]
            keep.append(chosen)
        keep = torch.as_tensor(keep, device=traj.device, dtype=torch.long)
        idx = keep[:, :, None, None].expand(-1, -1, self.T, 2)
        return traj.gather(1, idx), F.log_softmax(logit.gather(1, keep), -1)

    def loss(self, out, b):
        gt, valid = b["fut"][..., :2], b["fut_valid"].float()
        last = (valid * torch.arange(valid.shape[1], device=valid.device)).argmax(1)
        gt_end = gt[torch.arange(len(gt)), last]
        pos = torch.cdist(gt_end[:, None], self.anchors[None].expand(len(gt), -1, -1)).squeeze(1).argmin(1)
        tot, reg_sum, cls_sum = 0.0, 0.0, 0.0
        for traj, logit in out["layers"]:
            sel = traj[torch.arange(len(pos)), pos]
            reg = (F.smooth_l1_loss(sel, gt, reduction="none").sum(-1) * valid).sum() / valid.sum().clamp(min=1)
            cls = F.cross_entropy(logit, pos)
            tot = tot + reg + cls
            reg_sum += reg.item(); cls_sum += cls.item()
        n = len(out["layers"])
        return tot / n, dict(reg=reg_sum / n, cls=cls_sum / n)


class Wayformer(Predictor):
    def __init__(self, m, hist_steps, fut_steps, n_text_cats=0, use_text=False):
        m = dict(m, arch="mtr_lite")
        super().__init__(m, hist_steps, fut_steps, n_text_cats, use_text)
        d = self.d
        del self.agent_enc, self.encoder, self.mode_q, self.decoder
        self.arch = "wayformer"
        self.step_enc = mlp(AGENT_FEATS, d, d)
        self.time_emb = nn.Embedding(hist_steps, d)
        self.latents = nn.Parameter(torch.randn(m.get("n_latents", 64), d) * 0.02)
        self.cross = nn.TransformerDecoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                                activation="gelu", norm_first=True)
        enc = nn.TransformerEncoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                         activation="gelu", norm_first=True)
        self.latent_enc = nn.TransformerEncoder(enc, m["enc_layers"], enable_nested_tensor=False)
        self.mode_q = nn.Parameter(torch.randn(self.K, d))
        dec = nn.TransformerDecoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True,
                                         activation="gelu", norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, m["dec_layers"])

    def tokens(self, b, text_dropout=0.0):
        B, A, T, _ = b["agents"].shape
        st = self.step_enc(b["agents"]) + self.time_emb.weight[None, None, :T] + self.agent_type(b["agent_type"])[:, :, None]
        st = torch.cat([st[:, :1] + self.ego_flag, st[:, 1:]], 1)
        smask = b["agent_mask"][:, :, None] & (b["agents"][..., 8] > 0)
        pm = b["poly_mask"]
        pt = self.point_enc(b["poly_feat"]).masked_fill(~pm[..., None], -1e4).max(2).values
        pt = self.poly_out(pt) + self.poly_type(b["poly_type"])
        toks, masks = [st.flatten(1, 2), pt], [smask.flatten(1, 2), pm.any(-1)]
        if self.use_text:
            C = b["text"].shape[1]
            tx = self.text_proj(b["text"]) + self.text_cat.weight[None, :C]
            tm = b["text_mask"].bool()
            if self.training and text_dropout > 0:
                tm = tm & (torch.rand(B, 1, device=tx.device) >= text_dropout)
            toks.append(tx); masks.append(tm)
        return toks, masks

    def forward(self, b, text_dropout=0.0):
        toks, masks = self.tokens(b, text_dropout)
        x, valid = torch.cat(toks, 1), torch.cat(masks, 1)
        lat = self.latents[None].expand(len(x), -1, -1)
        lat = self.latent_enc(self.cross(lat, x, memory_key_padding_mask=~valid))
        summ = lat.mean(1)
        q = self.mode_q[None].expand(len(x), -1, -1) + summ[:, None]
        feats = self.norm(self.decoder(q, lat))
        traj = _cv(b, self.T)[:, None] + 5.0 * self.traj_head(feats).view(len(feats), self.K, self.T, 2)
        return dict(traj=traj, logp=F.log_softmax(self.score_head(feats).squeeze(-1), -1),
                    rep=torch.cat([summ, feats.mean(1)], -1))
