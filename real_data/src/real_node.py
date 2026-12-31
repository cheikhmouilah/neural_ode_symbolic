"""Neural ODE sur donnees reelles : champ f_theta(z) autonome, appris par appariement de vitesse (eq. 8, 10 de la partie theorique).
Pas de temps experimental ni de pseudotemps : le terme L_obs de l'eq. 9 est ABSENT (ecart documente dans docs/CONSISTENCE_THEORIE.md).
Le solveur (torchdiffeq, dopri5) sert a integrer le champ appris (trajectoires depuis les progeniteurs).
Portabilite cloud : support optionnel device (cpu/cuda) et checkpoints/reprise sans modifier la methode."""
import os, time, numpy as np, torch, torch.nn as nn
from pathlib import Path
from torchdiffeq import odeint
torch.set_num_threads(max(1, int(os.environ.get('NODE_THREADS', '1'))))   # 1 processus = 1 coeur ; le lanceur parallelise sur les coeurs


def _resolve_device(device=None):
    req = (device or os.environ.get('NEURAL_ODE_DEVICE', 'cpu')).strip().lower()
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if req.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(req)


class VF(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, d))

    def forward(self, t, x):
        return self.net(x)


def field_np(f, X):
    dev = next(f.parameters()).device
    with torch.no_grad():
        x_t = torch.as_tensor(np.asarray(X, np.float32).reshape(-1, X.shape[-1]), device=dev)
        return f(0.0, x_t).detach().cpu().numpy().astype(float).reshape(np.shape(X))


def _save_ckpt(path, f, opt, ep, bad, best, norm, n_train, lam):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(dict(
        model={k: v.detach().cpu().clone() for k, v in f.state_dict().items()},
        opt=opt.state_dict(),
        epoch=int(ep), bad=int(bad),
        best_val=float(best[0]), best_epoch=int(best[2]),
        best_state=None if best[1] is None else {k: v.detach().cpu().clone() for k, v in best[1].items()},
        norm=float(norm), n_train=int(n_train), lam_reg=float(lam),
        torch_rng=torch.get_rng_state(),
    ), str(tmp))
    os.replace(str(tmp), str(p))


def train_vel_node(Z, V, W, tr, va, cfg, seed, lam_reg=None, log=print,
                   device=None, checkpoint_path=None, checkpoint_every=50, resume=True):
    dev = _resolve_device(device)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = Z.shape[1]; lam = cfg['lam_reg'] if lam_reg is None else lam_reg
    tr = np.asarray(tr)
    if cfg.get('train_subsample', 1.0) < 1.0:
        tr = rng.choice(tr, size=int(cfg['train_subsample'] * len(tr)), replace=False)
    zt, vt, wt = [torch.as_tensor(a[tr], dtype=torch.float32, device=dev) for a in (Z, V, W)]
    zv, vv, wv = [torch.as_tensor(a[va], dtype=torch.float32, device=dev) for a in (Z, V, W)]
    norm = float((wt[:, None] * vt ** 2).sum(1).mean()) + 1e-12      # echelle des vitesses : perte sans dimension
    f = VF(d, cfg['hidden']).to(device=dev, dtype=torch.float32); opt = torch.optim.Adam(f.parameters(), lr=cfg['lr'])
    best = (np.inf, None, 0); t0 = time.time(); bad = 0; start_ep = 0
    if checkpoint_path and resume and Path(checkpoint_path).exists():
        ck = torch.load(str(checkpoint_path), map_location=dev, weights_only=False)
        f.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        best = (ck['best_val'], None if ck['best_state'] is None else {k: v.to(dev) for k, v in ck['best_state'].items()}, ck['best_epoch'])
        bad = int(ck['bad']); start_ep = int(ck['epoch']) + 1
        if 'torch_rng' in ck: torch.set_rng_state(ck['torch_rng'].cpu())
        log(f'  [resume] checkpoint loaded at ep={start_ep} best_val={best[0]:.4f} (best_ep={best[2]})')
    for ep in range(start_ep, cfg['epochs']):
        opt.zero_grad(); pred = f(0.0, zt)
        l_vel = (wt[:, None] * (vt - pred) ** 2).sum(1).mean() / norm                 # eq. (8) : L_vel
        reg = (pred ** 2).sum(1).mean() / norm if cfg['reg_type'] == 'magnitude' else 0.0   # R : magnitude du champ
        loss = l_vel + lam * reg; loss.backward(); nn.utils.clip_grad_norm_(f.parameters(), 5.0); opt.step()
        with torch.no_grad():
            lv = float((wv[:, None] * (vv - f(0.0, zv)) ** 2).sum(1).mean() / norm)
        if lv < best[0] - 1e-6: best = (lv, {k: x.clone() for k, x in f.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
            if bad > cfg['patience']:
                if checkpoint_path: _save_ckpt(checkpoint_path, f, opt, ep, bad, best, norm, len(tr), lam)
                break
        if checkpoint_path and checkpoint_every and ((ep + 1) % checkpoint_every == 0 or ep == cfg['epochs'] - 1):
            _save_ckpt(checkpoint_path, f, opt, ep, bad, best, norm, len(tr), lam)
        if ep % 100 == 0: log(f'  ep={ep:4d} train_vel={float(l_vel):.4f} val_vel={lv:.4f}')
    if best[1] is not None:
        f.load_state_dict(best[1])
    return f, dict(best_val=best[0], best_epoch=best[2], seconds=time.time() - t0, n_train=int(len(tr)), lam_reg=lam, norm=norm, device=str(dev))


def integrate(f, z0, T, n=60, rtol=1e-6, atol=1e-8, method='dopri5'):
    dev = next(f.parameters()).device
    t = torch.linspace(0, T, n, device=dev)
    with torch.no_grad():
        out = odeint(f, torch.as_tensor(np.asarray(z0, np.float32), device=dev), t, rtol=rtol, atol=atol, method=method)
    return out.permute(1, 0, 2).detach().cpu().numpy().astype(float)       # (cells, n, d)
