# PyTorch federated core for the joining protocol (HANDOVER_federation_growth.md section 3).
# Parameters are one flat vector p; the model is called through torch.func.functional_call.
# Mirrors fl/code/u3.py and u4.py: plain SGD, 10 local steps, batch 64, grad-norm clip 5, cosine lr within a phase.
import math, numpy as np, torch, torch.nn as nn
from torch.func import functional_call

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


class CNN1D(nn.Module):
    """Small 1-D CNN for raw multichannel windows. GroupNorm, so there are no running statistics to federate."""
    def __init__(self, cin, ncls, w=(32, 64, 64, 128)):
        super().__init__()
        L, c = [], cin
        for i, o in enumerate(w):
            L += [nn.Conv1d(c, o, 7, stride=2, padding=3), nn.GroupNorm(8, o), nn.ReLU()]; c = o
        self.f = nn.Sequential(*L); self.head = nn.Linear(c, ncls)
    def forward(self, x): return self.head(self.f(x).mean(-1))


class CNN2D(nn.Module):
    """Small 2-D CNN for images (CIFAR-10). GroupNorm, as CNN1D."""
    def __init__(self, cin, ncls, w=(32, 64, 128)):
        super().__init__()
        L, c = [], cin
        for o in w:
            L += [nn.Conv2d(c, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(), nn.Conv2d(o, o, 3, stride=2, padding=1), nn.GroupNorm(8, o), nn.ReLU()]; c = o
        self.f = nn.Sequential(*L); self.head = nn.Linear(c, ncls)
    def forward(self, x): return self.head(self.f(x).mean((-2, -1)))


class Site:
    """One client. Xtr/Xte are GPU tensors (n, C, T), ytr/yte int64."""
    def __init__(self, Xtr, ytr, Xte, yte, **meta):
        self.Xtr, self.ytr, self.Xte, self.yte = Xtr, ytr, Xte, yte; self.__dict__.update(meta)


class Fed:
    def __init__(self, model, ncls, steps=10):
        self.m = model.to(DEV); self.C = ncls; self.steps = steps  # local SGD steps per round
        self.names = [n for n, _ in model.named_parameters()]; self.shapes = [q.shape for _, q in model.named_parameters()]
        self.sizes = [q.numel() for _, q in model.named_parameters()]; self.NP = sum(self.sizes)

    def init(self, seed):
        torch.manual_seed(seed)
        for mod in self.m.modules():
            if hasattr(mod, 'reset_parameters'): mod.reset_parameters()
        return torch.cat([q.detach().reshape(-1) for q in self.m.parameters()]).clone()

    def P(self, p): return {n: t.view(s) for n, t, s in zip(self.names, torch.split(p, self.sizes), self.shapes)}
    def logits(self, p, X): return functional_call(self.m, self.P(p), (X,))

    def loss_grad(self, p, X, y):
        p = p.detach().requires_grad_(True); l = nn.functional.cross_entropy(self.logits(p, X), y)
        g, = torch.autograd.grad(l, p); return g

    def local(self, p, u, lr, gen, steps=None, bs=64, flip=False, anchor=None, mu=0.0):
        p = p.clone(); n = len(u.ytr)
        for _ in range(steps or self.steps):
            i = torch.randint(0, n, (bs,), device=DEV, generator=gen); y = u.ytr[i]
            if flip: y = (y + 1) % self.C
            g = self.loss_grad(p, u.Xtr[i], y); gn = g.norm()
            if gn > 5: g = g * (5 / gn)
            if anchor is not None: g = g + mu * (p - anchor)
            p -= lr * g
        return p

    def site_grad(self, p, u, gen, n=512):
        k = min(n, len(u.ytr)); i = torch.randperm(len(u.ytr), device=DEV, generator=gen)[:k]
        return self.loss_grad(p, u.Xtr[i], u.ytr[i])

    @torch.no_grad()
    def errs(self, p, us, bs=2048):
        out = []
        for u in us:
            w = 0
            for a in range(0, len(u.yte), bs): w += (self.logits(p, u.Xte[a:a + bs]).argmax(1) != u.yte[a:a + bs]).sum().item()
            out.append(w / len(u.yte))
        return np.array(out)

    def fed(self, p, I, G, rounds, seed, lr0, k, attack=None, defence='plain', M1=None, mu=0.0, refresh=5, n_bad=None, root=None, q_ffl=1.0, vtau=0.0, vrel=0.0, alphas=(1.0, 0.5, 0.25), clip_mult=1.0):
        """Continue training from p on incumbents I plus newcomers G.
        attack: None (honest) | flip | reverse | noise. Applied to every newcomer.
        defence: plain | penalty | median | trimmed | krum | fltrust | guard | guard_clip | gem | gem_clip | agem | qffl | vgate.
          vgate (ours): clip the newcomer updates as guard_clip, then admit the newcomer mean at the largest weight alpha in
            {1, 1/2, 1/4, 0} such that no incumbent's loss on its fixed check batch (256 of its own training samples, same batch
            for every candidate) rises by more than tau_i over the incumbents-only step, tau_i = vtau + vrel * |change of that
            incumbent's check loss under the incumbents-only step this round| (vrel makes the tolerance scale with the round's own movement). An outcome test on every incumbent,
            not a gradient projection. Assumes every incumbent can score a few candidate models per round (cross-silo).
          gem: GEM-style projection (Lopez-Paz and Ranzato 2017) of the newcomer mean update onto {d : g_i . d <= 0 for every
            incumbent gradient g_i}, i.e. only conflicting directions are removed (guard removes the whole span). agem: same with
            the single mean incumbent gradient (A-GEM). qffl: simplified q-FedAvg reweighting, each sampled client's update
            weighted by its current training loss ** q (q = 1). All are our reimplementations.
        clip_mult: clip radius for the *_clip and vgate arms = clip_mult x median incumbent update norm (1.0 is the default rule).
        Returns p and the mean share of the newcomer update kept by the guard (1.0 if no guard)."""
        rng = np.random.default_rng(seed); gen = torch.Generator(device=DEV); gen.manual_seed(seed)
        allc = [(u, 0) for u in I] + [(u, 1) for u in G]; Gm = None; kept = []
        if defence in ('vgate', 'gem_vgate'):
            vb = [torch.randperm(len(u.ytr), device=DEV, generator=gen)[:256] for u in I]
            def check(q):
                with torch.no_grad(): return torch.stack([nn.functional.cross_entropy(self.logits(q, u.Xtr[i]), u.ytr[i]) for u, i in zip(I, vb)])
        for r in range(rounds):
            lr = lr0 * 0.5 * (1 + math.cos(math.pi * r / rounds)); pI, pG = [], []
            sel_idx = rng.choice(len(allc), min(k, len(allc)), replace=False)
            for j in sel_idx:
                u, isg = allc[j]
                if not isg: pI.append(self.local(p, u, lr, gen, anchor=M1 if defence == 'penalty' else None, mu=mu)); continue
                if attack == 'flip': q = self.local(p, u, lr, gen, flip=True)
                else:
                    q = self.local(p, u, lr, gen)
                    if attack == 'reverse': q = p - 3 * (q - p)
                    elif attack == 'noise':
                        z = torch.randn(self.NP, device=DEV, generator=gen); q = p + 10 * (q - p).norm() * z / z.norm()
                pG.append(q)
            D = torch.stack([q - p for q in pI + pG])
            if defence == 'qffl':
                sel = [allc[j][0] for j in sel_idx if not allc[j][1]] + [allc[j][0] for j in sel_idx if allc[j][1]]  # same order as D
                with torch.no_grad():
                    w = torch.tensor([nn.functional.cross_entropy(self.logits(p, u.Xtr[::max(1, len(u.ytr) // 512)]), u.ytr[::max(1, len(u.ytr) // 512)]).item() for u in sel], device=DEV) ** q_ffl
                p = p + (w[:, None] * D).sum(0) / w.sum(); continue
            if defence == 'median': p = p + D.median(0).values; continue
            if defence == 'trimmed':
                b = int(0.2 * len(D)); s = D.sort(0).values; p = p + s[b:len(D) - b].mean(0); continue
            if defence == 'krum':
                f = n_bad if n_bad is not None else len(pG); m = max(1, len(D) - f - 2)
                d2 = torch.cdist(D, D) ** 2; sc = d2.sort(1).values[:, 1:m + 1].sum(1); p = p + D[sc.argmin()]; continue
            if defence == 'fltrust':
                g0 = self.local(p, root, lr, gen) - p  # server's own update on its small trusted root set
                cs = torch.relu(nn.functional.cosine_similarity(D, g0[None], dim=1))
                Dn = D * (g0.norm() / (D.norm(dim=1, keepdim=True) + 1e-12))
                p = p + (cs[:, None] * Dn).sum(0) / (cs.sum() + 1e-12); continue
            if defence in ('vgate', 'gem_vgate') and pI and pG:
                DG = D[len(pI):]; lim = clip_mult * D[:len(pI)].norm(dim=1).median(); DG = DG * torch.clamp(lim / (DG.norm(dim=1, keepdim=True) + 1e-12), max=1.0)
                dI, dG, n = D[:len(pI)].mean(0), DG.mean(0), len(pI) + len(pG)
                if defence == 'gem_vgate':  # GEM projection of the clipped newcomer mean first, then the outcome gate
                    if Gm is None or r % refresh == 0:
                        Gm = torch.stack([self.site_grad(p, u, gen) for u in I]).double(); A = Gm @ Gm.T; eta = 1.0 / (torch.linalg.eigvalsh(A)[-1] + 1e-12)
                    b = Gm @ dG.double(); v = torch.zeros_like(b)
                    for _ in range(200): v = torch.clamp(v - eta * (A @ v - b), min=0)
                    dG = dG - (Gm.T @ v).float()
                base = p + len(pI) * dI / n; L0 = check(base)
                tau = vtau + vrel * (L0 - check(p)).abs() if vrel > 0 else vtau; p = base; a_used = 0.0
                for a in alphas:
                    cand = p + a * len(pG) * dG / n
                    if ((check(cand) - L0) <= tau).all(): p = cand; a_used = a; break
                kept.append(a_used); continue
            d = torch.zeros_like(p)
            if pI: d += len(pI) * D[:len(pI)].mean(0)
            if pG:
                DG = D[len(pI):]
                if defence in ('guard_clip', 'gem_clip') and pI:
                    lim = clip_mult * D[:len(pI)].norm(dim=1).median(); DG = DG * torch.clamp(lim / (DG.norm(dim=1, keepdim=True) + 1e-12), max=1.0)
                dG = DG.mean(0)
                if defence in ('guard', 'guard_clip'):
                    if Gm is None or r % refresh == 0:
                        Gm = torch.stack([self.site_grad(p, u, gen) for u in I]).double(); A = Gm @ Gm.T
                        A += 1e-6 * A.trace() / len(A) * torch.eye(len(A), device=DEV, dtype=A.dtype); Ai = torch.linalg.inv(A)
                    n0 = dG.norm(); dG = dG - (Gm.T @ (Ai @ (Gm @ dG.double()))).float(); kept.append((dG.norm() / (n0 + 1e-12)).item())
                if defence in ('gem', 'gem_clip', 'agem'):
                    if Gm is None or r % refresh == 0:
                        Gm = torch.stack([self.site_grad(p, u, gen) for u in I]).double()
                        if defence == 'agem': Gm = Gm.mean(0, keepdim=True)
                        A = Gm @ Gm.T; eta = 1.0 / (torch.linalg.eigvalsh(A)[-1] + 1e-12)
                    n0 = dG.norm(); b = Gm @ dG.double(); v = torch.zeros_like(b)
                    for _ in range(200): v = torch.clamp(v - eta * (A @ v - b), min=0)  # dual of min |d'-d|^2 s.t. G d' <= 0
                    dG = dG - (Gm.T @ v).float(); kept.append((dG.norm() / (n0 + 1e-12)).item())
                d += len(pG) * dG
            p = p + d / (len(pI) + len(pG))
        return p, (float(np.mean(kept)) if kept else 1.0)

    def central(self, p, I, steps, seed, lr0, bs=64):
        """Pooled training on all incumbents' data, same step count: the centralised reference."""
        gen = torch.Generator(device=DEV); gen.manual_seed(seed)
        X = torch.cat([u.Xtr for u in I]); y = torch.cat([u.ytr for u in I]); p = p.clone()
        for s in range(steps):
            lr = lr0 * 0.5 * (1 + math.cos(math.pi * s / steps)); i = torch.randint(0, len(y), (bs,), device=DEV, generator=gen)
            g = self.loss_grad(p, X[i], y[i]); gn = g.norm()
            if gn > 5: g = g * (5 / gn)
            p -= lr * g
        return p
