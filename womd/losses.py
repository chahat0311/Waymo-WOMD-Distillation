"""Winner-takes-all trajectory loss and alignment-free distillation losses."""
import torch
import torch.nn.functional as F


def _ade(traj, gt, valid):
    """traj (B,K,T,2), gt (B,T,2), valid (B,T) -> (B,K) mean displacement over valid steps."""
    err = (traj - gt[:, None]).norm(dim=-1) * valid[:, None]
    return err.sum(-1) / valid.sum(-1, keepdim=True).clamp(min=1)


def wta_loss(out, b):
    gt, valid = b["fut"][..., :2], b["fut_valid"].float()
    ade = _ade(out["traj"], gt, valid)
    best = ade.argmin(1)
    sel = out["traj"][torch.arange(len(best)), best]                       # (B,T,2)
    reg = (F.smooth_l1_loss(sel, gt, reduction="none").sum(-1) * valid).sum() / valid.sum().clamp(min=1)
    cls = F.nll_loss(out["logp"], best)
    return reg + cls, dict(reg=reg.item(), cls=cls.item())


def repr_distill(s_rep, t_rep, proj):
    """FitNets-style: projected student representation -> teacher representation (cosine + MSE on unit vectors)."""
    s = F.normalize(proj(s_rep), dim=-1)
    t = F.normalize(t_rep.detach(), dim=-1)
    return (1 - (s * t).sum(-1)).mean() + F.mse_loss(s, t)


def traj_distill(s_out, t_out, valid):
    """Alignment-free output distillation (mode indices of teacher and student are unrelated).
    Each teacher mode k (weight p_k) is matched to its nearest student mode; regress it there and
    move the student's score mass to the matched modes."""
    tt, tp = t_out["traj"].detach(), t_out["logp"].detach().exp()          # (B,K,T,2), (B,K)
    st = s_out["traj"]
    v = valid.float()
    # pairwise ADE student j vs teacher k: (B,Ks,Kt)
    d = ((st[:, :, None] - tt[:, None]).norm(dim=-1) * v[:, None, None]).sum(-1) / v.sum(-1)[:, None, None].clamp(min=1)
    nn_idx = d.argmin(1)                                                     # (B,Kt) best student per teacher mode
    reg = (d.gather(1, nn_idx[:, None]).squeeze(1) * tp).sum(-1).mean()
    q = torch.zeros_like(s_out["logp"]).scatter_add_(1, nn_idx, tp)          # target distribution over student modes (any K)
    cls = -(q * s_out["logp"]).sum(-1).mean()
    return reg + cls
