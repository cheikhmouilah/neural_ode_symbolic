"""Modele B - Neural ODE (torchdiffeq, dopri5), apprentissage sur trajectoires avec curriculum d'horizon.
Portabilite cloud : support optionnel device (cpu/cuda) et checkpoints/reprise sans modifier la methode."""
import os, time, numpy as np, torch, torch.nn as nn
from pathlib import Path
from torchdiffeq import odeint
torch.set_num_threads(max(1, int(os.environ.get('NODE_THREADS', '1'))))


def _resolve_device(device=None):
    req = (device or os.environ.get('NEURAL_ODE_DEVICE', 'cpu')).strip().lower()
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if req.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(req)


class VF(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hidden, hidden, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hidden, 2, dtype=torch.float64),
        )

    def forward(self, t, x):
        return self.net(x)


def field_np(f, X):
    dev = next(f.parameters()).device
    dtype = next(f.parameters()).dtype
    with torch.no_grad():
        x_t = torch.as_tensor(np.asarray(X, float).reshape(-1, 2), dtype=dtype, device=dev)
        return f(0.0, x_t).detach().cpu().numpy().reshape(np.shape(X))


def predict(f, x0, t, cfg):
    dev = next(f.parameters()).device
    dtype = next(f.parameters()).dtype
    with torch.no_grad():
        out = odeint(f, torch.as_tensor(np.asarray(x0, float), dtype=dtype, device=dev),
                     torch.as_tensor(t, dtype=dtype, device=dev), rtol=cfg['rtol'], atol=cfg['atol'], method=cfg['solver'])
    return out.permute(1, 0, 2).detach().cpu().numpy()


def _save_ckpt(path, f, opt, sched, si, k, it, best, hist):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(dict(
        model= {kk: v.detach().cpu().clone() for kk, v in f.state_dict().items()},
        opt=opt.state_dict(), sched=sched.state_dict(),
        stage=si, stage_iter=k, total_iter=it,
        best_val=float(best[0]),
        best_state=None if best[1] is None else {kk: v.detach().cpu().clone() for kk, v in best[1].items()},
        hist=hist,
        torch_rng=torch.get_rng_state(),
    ), str(tmp))
    os.replace(str(tmp), str(p))


def train_node(t, Xtr, Xva, cfg, seed, Vtr=None, log=print, perturb_rel=0.0,
               device=None, checkpoint_path=None, checkpoint_every=50, resume=True):
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    f = VF(cfg['hidden']).to(dev)
    if perturb_rel:      # sonde de sensibilite : perturbation relative des poids initiaux (generateur separe : le tirage nominal n'est pas modifie)
        g_ = torch.Generator().manual_seed(seed + 99991)
        with torch.no_grad():
            for p_ in f.parameters(): p_.mul_(1.0 + perturb_rel * torch.randn(p_.shape, generator=g_, dtype=p_.dtype).to(dev))
    opt = torch.optim.Adam(f.parameters(), lr=cfg['lr'])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg['lr_decay'])
    dtype = next(f.parameters()).dtype
    tt = torch.as_tensor(t, dtype=dtype, device=dev); Xt = torch.as_tensor(Xtr, dtype=dtype, device=dev); Xv = torch.as_tensor(Xva, dtype=dtype, device=dev)
    Vt = None if Vtr is None else torch.as_tensor(Vtr, dtype=dtype, device=dev).reshape(-1, 2)
    vw = cfg.get('velocity_weight', 0.0)
    best = (np.inf, None); it = 0; t0 = time.time(); hist = []
    start_si, start_k = 0, 0
    if checkpoint_path and resume and Path(checkpoint_path).exists():
        ck = torch.load(str(checkpoint_path), map_location=dev, weights_only=False)
        f.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        best = (ck['best_val'], None if ck['best_state'] is None else {kk: v.to(dev) for kk, v in ck['best_state'].items()})
        hist = ck['hist']; it = int(ck['total_iter'])
        start_si = int(ck['stage']); start_k = int(ck['stage_iter']) + 1
        if 'torch_rng' in ck: torch.set_rng_state(ck['torch_rng'].cpu())
        log(f"  [resume] checkpoint loaded at stage={start_si} k={start_k} total_it={it} best_val={best[0]:.3e}")
    stages = list(zip(cfg['curriculum_points'], cfg['iters_per_stage']))
    for si, (npts, iters) in enumerate(stages):
        if si < start_si: continue
        k0 = start_k if si == start_si else 0
        for k in range(k0, iters):
            opt.zero_grad()
            pred = odeint(f, Xt[:, 0, :], tt[:npts], rtol=cfg['rtol'], atol=cfg['atol'], method=cfg['solver']).permute(1, 0, 2)
            loss = ((pred - Xt[:, :npts, :]) ** 2).mean()
            if vw > 0 and Vt is not None:
                loss = loss + vw * ((f(0.0, Xt.reshape(-1, 2)) - Vt) ** 2).mean()
            loss.backward(); nn.utils.clip_grad_norm_(f.parameters(), 5.0); opt.step(); sched.step(); it += 1
            if it % 50 == 0 or (si == len(stages) - 1 and k == iters - 1):
                with torch.no_grad():
                    pv = odeint(f, Xv[:, 0, :], tt, rtol=cfg['rtol'], atol=cfg['atol'], method=cfg['solver']).permute(1, 0, 2)
                    vl = float(((pv - Xv) ** 2).mean())
                hist.append((it, float(loss), vl)); log(f"  it={it:4d} stage={si} npts={npts:2d} train={float(loss):.3e} val(full)={vl:.3e} t={time.time()-t0:.0f}s")
                if si == len(stages) - 1 and vl < best[0]:
                    best = (vl, {k_: v.clone() for k_, v in f.state_dict().items()})
            if checkpoint_path and checkpoint_every and (it % checkpoint_every == 0 or (si == len(stages) - 1 and k == iters - 1)):
                _save_ckpt(checkpoint_path, f, opt, sched, si, k, it, best, hist)
    if best[1] is not None:
        f.load_state_dict(best[1])
    return f, dict(best_val=best[0], history=hist, seconds=time.time() - t0, device=str(dev))
