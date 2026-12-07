import torch
import torch.nn.functional as F


def _weighted_huber(p, yc, delta, eps):
    el = F.huber_loss(p, yc, reduction="none", delta=delta)
    w = torch.abs(yc)
    s = w.sum(0)
    out = (w * el).sum(0) / s.clamp_min(eps)
    return torch.where(s <= eps, el.mean(0), out).mean()


def _wcorr(p, y, w, eps):
    s = w.sum(0).clamp_min(eps)
    mp = (w * p).sum(0) / s
    my = (w * y).sum(0) / s
    dp, dy = p - mp, y - my
    cov = (w * dp * dy).sum(0)
    vp = (w * dp * dp).sum(0)
    vy = (w * dy * dy).sum(0)
    return (cov / torch.sqrt((vp * vy).clamp_min(eps))).clamp(-1, 1)


def loss_topq(pred, target, mask, delta=1.0, corr_weight=0.10,
              q=0.2, hard=False, metric_clip=2.0, eps=1e-8):
    """C2: correlation (and optionally Huber) restricted to top-q rows by |clip(y)|."""
    v = mask.reshape(-1).bool()
    p = pred.reshape(-1, pred.shape[-1])[v]
    y = target.reshape(-1, target.shape[-1])[v]
    if p.numel() == 0:
        return pred.sum() * 0.0, 0.0, 0.0

    yc = torch.clamp(y, -metric_clip, metric_clip)
    w_all = torch.abs(yc)

    if hard:
        keep = torch.zeros_like(w_all, dtype=torch.bool)
        n = p.shape[0]
        k = max(2, int(q * n))
        for j in range(p.shape[1]):
            idx = torch.topk(w_all[:, j], k).indices
            keep[idx, j] = True
        huber_el = F.huber_loss(p, yc, reduction="none", delta=delta)
        num = (huber_el * w_all * keep).sum(0)
        den = (w_all * keep).sum(0).clamp_min(eps)
        huber = (num / den).mean()
    else:
        huber = _weighted_huber(p, yc, delta, eps)

    if corr_weight <= 0 or p.shape[0] < 2:
        return huber, float(huber.detach()), 0.0

    pc = torch.clamp(p, -metric_clip, metric_clip)
    n = pc.shape[0]
    k = max(2, int(q * n))
    cs = []
    for j in range(pc.shape[1]):
        idx = torch.topk(w_all[:, j], k).indices
        cs.append(1.0 - _wcorr(pc[idx, j:j+1], yc[idx, j:j+1],
                               w_all[idx, j:j+1], eps)[0])
    corr = torch.stack(cs).mean()
    total = huber + corr_weight * corr
    return total, float(huber.detach()), float(corr.detach())


class GlobalMomentCorr:
    """C1: centre/scale by cross-chunk running moments, gradient through current chunk."""

    def __init__(self, n_targets=2, beta=0.995, eps=1e-8, device="cpu"):
        self.beta, self.eps = beta, eps
        self.mp = torch.zeros(n_targets, device=device)
        self.my = torch.zeros(n_targets, device=device)
        self.vp = torch.ones(n_targets, device=device)
        self.vy = torch.ones(n_targets, device=device)
        self.init = False

    def reset(self):
        self.init = False

    def __call__(self, pred, target, mask, delta=1.0, corr_weight=0.10,
                 metric_clip=2.0):
        v = mask.reshape(-1).bool()
        p = pred.reshape(-1, pred.shape[-1])[v]
        y = target.reshape(-1, target.shape[-1])[v]
        if p.numel() == 0:
            return pred.sum() * 0.0, 0.0, 0.0

        yc = torch.clamp(y, -metric_clip, metric_clip)
        pc = torch.clamp(p, -metric_clip, metric_clip)
        w = torch.abs(yc)
        huber = _weighted_huber(p, yc, delta, self.eps)

        s = w.sum(0).clamp_min(self.eps)
        mp_c = (w * pc).sum(0) / s
        my_c = (w * yc).sum(0) / s
        vp_c = (w * (pc - mp_c.detach()) ** 2).sum(0) / s
        vy_c = (w * (yc - my_c) ** 2).sum(0) / s

        if not self.init:
            self.mp, self.my = mp_c.detach(), my_c.detach()
            self.vp, self.vy = vp_c.detach(), vy_c.detach()
            self.init = True

        dp = pc - self.mp
        dy = yc - self.my
        cov = (w * dp * dy).sum(0) / s
        vp_now = (w * dp * dp).sum(0) / s
        denom = torch.sqrt((vp_now * self.vy).clamp_min(self.eps))
        corr = (cov / denom).clamp(-1, 1)
        corr_loss = (1.0 - corr).mean()

        b = self.beta
        self.mp = (b * self.mp + (1 - b) * mp_c).detach()
        self.my = (b * self.my + (1 - b) * my_c).detach()
        self.vp = (b * self.vp + (1 - b) * vp_c).detach()
        self.vy = (b * self.vy + (1 - b) * vy_c).detach()

        total = huber + corr_weight * corr_loss
        return total, float(huber.detach()), float(corr_loss.detach())