"""1D U-Net that segments the hourly series into wet / dry hours (Ronneberger et al. 2015, adapted to 1D).

Input : a 72-hour window (previous day, target day, next day) of hourly weather channels.
Output: the wetness fraction of each of the 24 hours of the target day; dh = sum over the day.
Loss  : BCE on hourly wetness (masked where h is missing) + L1 on the daily sum (the metric is the MAE).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CH = ["t", "u", "td", "dpd", "rr", "rg", "vt", "vx", "i5", "dt_i5", "dpd_i5", "vpd", "rr_cum6", "h_since_rain",
      "h_humid_run"]
# raw measurements only (no variable computed with a physical formula), for the ablation without physics
RAW_CH = ["t", "u", "rr", "rg", "vt", "vx", "i5", "rr_cum6", "h_since_rain", "h_humid_run"]
STATIC = ["altitude", "latitude"]
W_BEFORE, W_AFTER = 24, 24  # hours of context on each side of the target day


def build_arrays(hg, stations, post_value=None, regime_date=pd.Timestamp("2018-04-01"), ch=None):
    """Return (A: hours x channels float32, day_index DataFrame with the row of hour 1 of each day, hourly h)."""
    hg = hg.reset_index(drop=True)
    ch = CH if ch is None else ch
    A = np.zeros((len(hg), len(ch) * 2 + len(STATIC) + 5), dtype=np.float32)
    for j, c in enumerate(ch):
        v = hg[c].values.astype(np.float32)
        A[:, j] = np.nan_to_num(v)
        A[:, len(ch) + j] = np.isnan(v)
    st = stations.set_index("station_id")
    k = 2 * len(ch)
    for c in STATIC:
        A[:, k] = hg.station_id.map(st[c]).values; k += 1
    A[:, k] = np.sin(2 * np.pi * hg.heure / 24); k += 1
    A[:, k] = np.cos(2 * np.pi * hg.heure / 24); k += 1
    doy = hg.date.dt.dayofyear.values
    A[:, k] = np.sin(2 * np.pi * doy / 365.25); k += 1
    A[:, k] = np.cos(2 * np.pi * doy / 365.25); k += 1
    A[:, k] = (hg.date >= regime_date).values if post_value is None else post_value
    seg = hg.station_id.values
    first = (hg.heure.values == 1)
    di = pd.DataFrame({"station_id": seg[first], "date": hg.date.values[first], "row": np.where(first)[0]})
    # station segment bounds
    b = hg.groupby("station_id", sort=False).apply(lambda g: pd.Series({"lo": g.index.min(), "hi": g.index.max()}))
    di = di.merge(b, left_on="station_id", right_index=True)
    h = hg["h"].values.astype(np.float32) if "h" in hg else None
    return A, di, h


class Norm:
    def fit(self, A, rows, nc=None):
        s = A[rows]
        self.mu = s.mean(0); self.sd = s.std(0) + 1e-6
        nc = len(CH) if nc is None else nc
        self.mu[nc:2 * nc] = 0; self.sd[nc:2 * nc] = 1  # masks unchanged
        return self

    def __call__(self, x):
        return (x - self.mu) / self.sd


def windows(A, di_rows, lo, hi, L=W_BEFORE + 24 + W_AFTER):
    idx = di_rows[:, None] - W_BEFORE + np.arange(L)[None, :]
    idx = np.clip(idx, lo[:, None], hi[:, None])
    return idx


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.GELU(),
                               nn.Conv1d(o, o, 3, padding=1), nn.BatchNorm1d(o), nn.GELU())

    def forward(self, x):
        return self.f(x)


class UNet1D(nn.Module):
    def __init__(self, cin, base=32):
        super().__init__()
        self.e1 = Block(cin, base); self.e2 = Block(base, base * 2); self.e3 = Block(base * 2, base * 4)
        self.b = Block(base * 4, base * 8)
        self.pool = nn.MaxPool1d(2)
        self.u3 = nn.ConvTranspose1d(base * 8, base * 4, 2, stride=2); self.d3 = Block(base * 8, base * 4)
        self.u2 = nn.ConvTranspose1d(base * 4, base * 2, 2, stride=2); self.d2 = Block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose1d(base * 2, base, 2, stride=2); self.d1 = Block(base * 2, base)
        self.out = nn.Conv1d(base, 1, 1)

    def forward(self, x):  # x: B x C x 72
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))  # 72 -> 36 -> 18 -> 9
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)[:, 0, W_BEFORE:W_BEFORE + 24]  # logits of the 24 target hours


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_device_normalized(A, norm):
    """Normalise the whole hourly matrix once and keep it on the device (fits easily on a 16 GB T4)."""
    return torch.from_numpy(norm(A).astype(np.float32)).to(DEVICE)


def train_unet(A, di, h, train_mask, epochs=8, bs=256, lr=2e-3, seed=0, lam=0.05, base=32, verbose=True,
               weights=None, nc=None):
    torch.manual_seed(seed); np.random.seed(seed)
    rows = di.row.values[train_mask]; lo = di.lo.values[train_mask]; hi = di.hi.values[train_mask]
    widx = windows(A, rows, lo, hi)
    norm = Norm().fit(A, widx[::7].ravel(), nc=nc)
    Y = h[rows[:, None] + np.arange(24)[None, :]]
    M = ~np.isnan(Y); Y = np.nan_to_num(Y)
    At = _to_device_normalized(A, norm)
    Wt = torch.from_numpy(widx).to(DEVICE)
    Yt = torch.from_numpy(Y).to(DEVICE); Mt = torch.from_numpy(M).float().to(DEVICE)
    Wd = torch.ones(len(rows), device=DEVICE) if weights is None else \
        torch.as_tensor(np.asarray(weights, dtype=np.float32), device=DEVICE)
    model = UNet1D(A.shape[1], base=base).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(rows); steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, device=DEVICE); tot = 0.0
        for a in range(0, n, bs):
            b = perm[a:a + bs]
            x = At[Wt[b]].transpose(1, 2)  # B x C x 72
            y = Yt[b]; m = Mt[b]; wb = Wd[b]
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
                logit = model(x)
            logit = logit.float()
            mw = m * wb[:, None]
            l1 = (bce(logit, y) * mw).sum() / mw.sum().clamp(min=1e-6)
            p = torch.sigmoid(logit)
            full = m.sum(1) >= 20
            l2 = ((((p * m).sum(1) - (y * m).sum(1)).abs() * wb)[full].sum() / wb[full].sum().clamp(min=1e-6)
                  if full.any() else 0 * l1)
            loss = l1 + lam * l2
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(b)
        if verbose:
            print(f"  [unet] epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    model.eval()
    del At, Wt, Yt, Mt
    if amp:
        torch.cuda.empty_cache()
    return model, norm


@torch.no_grad()
def predict_unet(model, norm, A, di, mask=None, bs=4096):
    sel = np.ones(len(di), bool) if mask is None else mask
    rows = di.row.values[sel]; widx = windows(A, rows, di.lo.values[sel], di.hi.values[sel])
    At = _to_device_normalized(A, norm)
    out = np.empty(len(rows), np.float32)
    amp = DEVICE.type == "cuda"
    for a in range(0, len(rows), bs):
        x = At[torch.from_numpy(widx[a:a + bs]).to(DEVICE)].transpose(1, 2)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
            logit = model(x)
        out[a:a + bs] = torch.sigmoid(logit.float()).sum(1).cpu().numpy()
    del At
    return out
