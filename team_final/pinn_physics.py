"""Physics-informed recurrent network (PINN) of the leaf. Its latent physical states become features.

A bidirectional GRU reads the hourly weather and predicts, every hour, what the station does not measure:
    dT  leaf - air temperature offset (K)          N   cloud fraction (0-1, also at night)
    s   scale of the leaf boundary-layer resistance  W0  initial water film (mm)
These feed explicit physical equations:
    leaf energy balance   alpha*Rg + 0.97*(eps_sky*sigma*Ta^4 - sigma*Tl^4) - H - LE = 0   (residual in the loss)
                          eps_sky = (1-N)*Brutsaert(ea, Ta) + N ;  H = rho*cp*(Tl-Ta)/rb ;
                          LE = rho*cp*(es(Tl)-ea)/(gamma*rb), limited by the water on the leaf (LE < 0 = dew)
    boundary layer        wind at 0.5 m from the 2 m wind (log profile, z0 = 3 cm), rb = 307*sqrt(d/u), d = 5 cm
    water film            W(t+1) = min(Wmax, max(0, W + a*rain - LE/lambda))              (exact recursion)
    hygroscopic sorption  Ws(t+1) = Ws + (1-exp(-1/tau))*(Weq(RH at the leaf) - Ws)        (exact recursion)
    hourly averaging      h(t) = mean of the wet probability at the start and at the end of the hour
Optional physics (constructor flags, all off = previous version):
    ice   frozen fraction f = sigmoid((Tf - Tl)/sf) of the film; vapour pressure over ice (frost point), latent heat
          of sublimation, heat of fusion in the energy balance, and an electrical measurement equation: ice hardly
          conducts, so the sensor reads  p = p_wet * (1 - kappa*f)
    fog   occult deposition (fog, drizzle below the gauge resolution): F = eta * u(0.5 m) * c, with a latent liquid
          water content c (0-0.3 g/m3) predicted by the network and allowed only near saturation; F feeds the film
    salt  soluble deposit on the sensor, absorbing water well below saturation (deliquescence): dry load
          S <- S*exp(-rain/5 mm) + (1-S)/10 days (washed by rain), scaled by k0 + k1*exp(-distance to the sea/D0);
          brine volume ~ load * aw/(1-aw) (Raoult) above an onset humidity; its conductance can only INCREASE the
          wet probability (monotone term added to the output logit)
Loss = BCE(h) + 0.3 * energy residual^2 + 0.2 * (N - clearness-index prior)^2 (daytime) + 1e-3 * dT^2.
Learned physical parameters: Wmax, rain capture a, solar absorptivity alpha, tau, sorption capacity and RH onset.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IN_COLS = ["t", "u", "i5", "rgw", "vt", "vx", "rr", "vpd", "dd", "dd5", "sin_elev", "kt_fill", "rn", "pm_wet",
           "hs", "hc", "ds", "dc", "u8", "u9", "altitude", "latitude", "post"]
# ablation without any physics: raw measurements only (no derived physical variable)
RAW_COLS = ["t", "u", "i5", "rgw", "vt", "vx", "rr", "hs", "hc", "ds", "dc", "u8", "u9", "altitude", "latitude", "post"]
STATE_NAMES = ["pinn_p", "pinn_dT", "pinn_dpl", "pinn_rhl", "pinn_N", "pinn_W", "pinn_Ws",
               "pinn_LE", "pinn_LEpot", "pinn_Rn", "pinn_H"]
BURN = 12            # hours at the start of each training window without loss (spin-up of the recursions)
SIGMA = 5.67e-8
LAMBDA = 2.45e6
LAMBDA_F = 3.34e5    # latent heat of fusion (J/kg)
EXTRA_STATES = ["pinn_ice", "pinn_fice", "pinn_fog", "pinn_brine"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _es(t):
    return 0.6108 * torch.exp(17.27 * t / (t + 237.3))


COAST_FILE = "ne_10m_coastline.geojson"
COAST_BOXES = [(-7, 11, 40.5, 52.5), (-63, -60, 15, 17.5), (-55.5, -50.5, 3.5, 7)]    # mainland, Guadeloupe, Guiana


def read_coast(external_dir):
    """Coastline points (lon, lat; every ~0.01 degree) from the raw Natural Earth file (see external_data.md)."""
    here = os.path.dirname(os.path.abspath(__file__))
    tried = [os.path.join(d, COAST_FILE) for d in (external_dir, os.path.join(here, "external")) if d]
    path = next((f for f in tried if os.path.exists(f)), None)
    if path is None:
        raise FileNotFoundError(f"{COAST_FILE} not found in {tried}: see external_data.md, or use sensor_physics=False")
    with open(path, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    pts = []
    for ft in feats:
        g = ft["geometry"]
        for line in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            c = np.array(line)[:, :2]
            for a, b in zip(c[:-1], c[1:]):
                if any(x0 <= a[0] <= x1 and y0 <= a[1] <= y1 for x0, x1, y0, y1 in COAST_BOXES):
                    n = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.01)))
                    pts.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(pts)


def sea_distance(lon, lat, coast):
    """Distance (km) from a station to the nearest coastline point."""
    return np.sqrt(((coast[:, 0] - lon) * np.cos(np.deg2rad(lat))) ** 2 + (coast[:, 1] - lat) ** 2).min() * 111.2


def dry_deposit(rr, sid, r0=5.0, tau=240.0):
    """Soluble deposit (0-1): builds up in ~10 days, washed off by rain. Restarts at 0.5 for each station."""
    wash, out, prev, S = np.exp(-np.nan_to_num(rr) / r0).tolist(), np.empty(len(rr), dtype="float32"), None, 0.5
    for i, s in enumerate(sid):
        if s != prev:
            S, prev = 0.5, s
        S = S * wash[i]
        S += (1.0 - S) / tau
        out[i] = S
    return out


def _es_ice(t):
    return 0.6108 * torch.exp(21.875 * t / (t + 265.5))


class LeafPINN(nn.Module):
    def __init__(self, n_in, hid=48, leaf_d=0.05, ice=False, fog=False, salt=False, plain=False):
        super().__init__()
        self.plain = plain                    # ablation: same GRU and inputs, output read directly from the GRU
        if plain:
            ice = fog = salt = False
        self.ice, self.fog, self.salt = ice, fog, salt
        self.head_plain = nn.Sequential(nn.Linear(2 * hid, 32), nn.ReLU(), nn.Linear(32, 1)) if plain else None
        self.gru = nn.GRU(n_in, hid, batch_first=True, bidirectional=True)
        self.head_phys = nn.Linear(2 * hid, 4 + int(fog))
        self.head_out = nn.Sequential(nn.Linear(2 * hid + 3 + int(ice) + int(fog), 32), nn.ReLU(), nn.Linear(32, 1))
        self.log_wmax = nn.Parameter(torch.tensor(np.log(0.15), dtype=torch.float32))   # film capacity (mm)
        self.logit_a = nn.Parameter(torch.tensor(1.0))                                   # rain capture
        self.logit_alpha = nn.Parameter(torch.tensor(0.0))                               # solar absorptivity
        self.log_tau = nn.Parameter(torch.tensor(np.log(3.0), dtype=torch.float32))     # sorption time (h)
        self.log_wh = nn.Parameter(torch.tensor(np.log(0.05), dtype=torch.float32))     # sorption capacity (mm)
        self.logit_rh0 = nn.Parameter(torch.tensor(1.7))                                 # sorption onset RH
        self.leaf_d = leaf_d
        if ice:
            self.t_f = nn.Parameter(torch.tensor(-1.0))                                  # freezing temperature (C)
            self.log_sf = nn.Parameter(torch.tensor(0.0))                                # width of the transition (K)
            self.logit_kappa = nn.Parameter(torch.tensor(1.0))                           # loss of signal of ice
        if salt:
            self.log_d0 = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))   # inland decay (km)
            self.log_k0 = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))   # background load
            self.log_k1 = nn.Parameter(torch.tensor(0.0))                                # load at the shore
            self.logit_rhd = nn.Parameter(torch.tensor(0.85))                            # onset RH (0.70)
            self.g_salt = nn.Parameter(torch.tensor(-1.0))                               # gain = softplus(.)
        if fog:
            self.log_eta = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))  # collection efficiency
            self.rh_c = nn.Parameter(torch.tensor(0.97))                                 # onset RH of fog
            with torch.no_grad():
                self.head_phys.bias[4] = -2.0

    def forward(self, x, raw, full=False):
        Ta, ea, Rg, u2, rain, pres = raw[..., 0], raw[..., 2], raw[..., 3], raw[..., 4], raw[..., 5], raw[..., 6]
        hid, _ = self.gru(x)
        ph = self.head_phys(hid)
        dT = 8.0 * torch.tanh(ph[..., 0])
        N = torch.sigmoid(ph[..., 1])
        s = torch.exp(0.5 * torch.tanh(ph[..., 2]))
        Tl = Ta + dT
        rb = (307.0 * torch.sqrt(self.leaf_d / (u2.clamp(min=0.2) * 0.67)) * s).clamp(max=400.0)
        gamma, rho_cp = 0.665e-3 * pres, 1216.0 * pres / 101.3
        TaK, TlK = Ta + 273.15, Tl + 273.15
        eps_sky = (1 - N) * 1.24 * ((ea * 10.0) / TaK) ** (1.0 / 7.0) + N
        Rn = torch.sigmoid(self.logit_alpha) * Rg + 0.97 * (eps_sky * SIGMA * TaK ** 4 - SIGMA * TlK ** 4)
        H = rho_cp * (Tl - Ta) / rb
        esl, lat = _es(Tl), LAMBDA
        if self.ice:
            f = torch.sigmoid((self.t_f - Tl) / torch.exp(self.log_sf))                  # frozen fraction
            esl = (1 - f) * esl + f * _es_ice(Tl.clamp(max=0.0))
            lat = LAMBDA + f * LAMBDA_F
        LEpot = rho_cp * (esl - ea) / (gamma * rb * 1.1) * (lat / LAMBDA)                # W/m2
        Epot = LEpot / lat * 3600.0                                                      # mm/h
        fogw = torch.zeros_like(Ta)
        if self.fog:
            rh = ea / _es(raw[..., 1])
            c = 0.3 * torch.sigmoid(ph[..., 4]) * torch.sigmoid((rh - self.rh_c) / 0.01)  # g/m3
            fogw = torch.exp(self.log_eta) * (u2 * 0.67) * c * 3.6                       # mm/h
        wmax, a = torch.exp(self.log_wmax), torch.sigmoid(self.logit_a)
        wh, rh0 = torch.exp(self.log_wh), torch.sigmoid(self.logit_rh0)
        k_s = 1 - torch.exp(-1.0 / torch.exp(self.log_tau))
        RHl = (ea / _es(Tl)).clamp(0, 1.2)
        Weq = wh * torch.relu((RHl - rh0) / (1 - rh0)) ** 2
        W = wmax * torch.sigmoid(ph[:, 0, 3])
        Ws = torch.zeros_like(W)
        Wl, Wsl, El = [], [], []
        for k in range(x.shape[1]):
            phi = torch.where(Epot[:, k] < 0, torch.ones_like(W), W / (W + 0.02))
            E_k = Epot[:, k] * phi
            W = torch.minimum(torch.clamp(W + a * rain[:, k] + fogw[:, k] - E_k, min=0.0), wmax)
            Ws = Ws + k_s * (Weq[:, k] - Ws)
            Wl.append(W); Wsl.append(Ws); El.append(E_k)
        W, Ws, LE = torch.stack(Wl, 1), torch.stack(Wsl, 1), torch.stack(El, 1) * lat / 3600.0
        Ice, fice, Qf = torch.zeros_like(W), torch.zeros_like(W), 0.0
        if self.ice:
            Ice, fice = f * W, f
            Qf = LAMBDA_F / 3600.0 * torch.cat([torch.zeros_like(Ice[:, :1]), Ice[:, 1:] - Ice[:, :-1]], 1)
            W = W - Ice                                                                  # liquid water only
        cols = [hid, (W / wmax).unsqueeze(-1), torch.log1p(W * 50).unsqueeze(-1), torch.log1p(Ws * 50).unsqueeze(-1)]
        if self.ice:
            cols.append(torch.log1p(Ice * 50).unsqueeze(-1))
        if self.fog:
            cols.append(torch.log1p(fogw * 50).unsqueeze(-1))
        if self.plain:                        # no physics in the output: plain recurrent network
            sg = torch.sigmoid(self.head_plain(hid).squeeze(-1))
        else:
            sg = torch.sigmoid(self.head_out(torch.cat(cols, -1)).squeeze(-1))
        if self.salt:
            aw = RHl.clamp(max=0.97)
            load = raw[..., 9] * (torch.exp(self.log_k0) + torch.exp(self.log_k1) * torch.exp(-raw[..., 10] / torch.exp(self.log_d0)))
            brine = load * aw / (1 - aw) * torch.sigmoid((aw - torch.sigmoid(self.logit_rhd)) / 0.04)
            sg = torch.sigmoid(torch.logit(sg.clamp(1e-6, 1 - 1e-6)) + nn.functional.softplus(self.g_salt) * torch.log1p(brine))
        if self.ice:
            sg = sg * (1 - torch.sigmoid(self.logit_kappa) * f)                          # ice hardly conducts
        p = 0.5 * (sg + torch.cat([sg[:, :1], sg[:, :-1]], 1))      # h = wet fraction of the PREVIOUS hour
        if full:
            return dict(p=p, dT=dT, Tl=Tl, RHl=RHl, N=N, W=W, Ws=Ws, LE=LE, LEpot=LEpot, Rn=Rn, H=H, Ice=Ice, fice=fice, fog=fogw,
                        brine=brine if self.salt else torch.zeros_like(W))
        return p, (Rn - H - LE + Qf) / 100.0, dT, N


def prepare(h, stats=None, coast=None, cols=None):
    """Normalised network inputs, raw physical drivers, labels and validity mask from an hourly frame."""
    X = h[IN_COLS if cols is None else cols].astype("float32").copy()
    X["rr"] = np.log1p(X["rr"].fillna(0))
    dsea = dep = np.zeros(len(h), dtype="float32")
    if coast is not None:                                           # marine deposit: distance to the sea, washed load
        pos = h.groupby("station_id")[["longitude", "latitude"]].first()
        dsea = h.station_id.map({s: sea_distance(r.longitude, r.latitude, coast) for s, r in pos.iterrows()}).values
        dep = dry_deposit(h.rr.values, h.station_id.values)
        X["log_dsea"], X["deposit"] = np.log1p(dsea).astype("float32"), dep
    if stats is None:
        stats = (X.mean(), X.std().replace(0, 1))
    Xn = ((X - stats[0]) / stats[1]).fillna(0).clip(-6, 6).values.astype("float32")
    t = h.t.fillna(10)
    Ta = h.i5.fillna(h.t).fillna(10).values
    ea = (0.6108 * np.exp(17.27 * t / (t + 237.3)) * h.u.fillna(80).clip(1, 100) / 100).values
    pres = (101.3 * np.exp(-h.altitude / 8434.0)).values
    N0 = np.clip(1 - (h.kt_fill.fillna(0.7) - 0.3) / 0.7, 0, 1).values      # cloud prior from clearness index
    N0m = h.kt.notna().values.astype("float32")                              # prior only in daytime
    raw = np.stack([Ta, t.values, ea, h.rgw.fillna(0).values, (h.vt.fillna(3) / 3.6).values,
                    h.rr.fillna(0).values, pres, N0, N0m, dep, dsea], 1).astype("float32")
    valid = (h.t.notna() & h.u.notna() & h.i5.notna() & h.rgw.notna()).values
    y = h.h.values.astype("float32") if "h" in h.columns else np.full(len(h), np.nan, dtype="float32")
    return Xn, raw, y, valid, stats


def train(Xn, raw, y, valid, sid, epochs=12, L=96, bs=256, lr=3e-3, lam_e=0.3, lam_n=0.2, seed=0, w=None,
          verbose=False, hour=None, lam_d=0.05, ice=False, fog=False, salt=False, physics=True):
    """Rows of each station must be contiguous and in time order. Returns None if there is too little data.
    w: optional per-row weight of the hourly label in the BCE (EM reliability of the day, 0 = excluded)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    starts = []
    for s in pd.unique(sid):
        idx = np.where(sid == s)[0]
        first = idx[0]
        if hour is not None:  # align windows on day starts (hour 1) so that each window holds whole days
            h1 = idx[hour[idx] == 1]
            first = h1[0] if len(h1) else idx[0]
        starts.append(np.arange(first, idx[-1] - L, L // 2))
    starts = np.concatenate(starts) if starts else np.array([], dtype=np.int64)
    if len(starts) == 0:
        return None
    model = LeafPINN(Xn.shape[1], ice=ice, fog=fog, salt=salt, plain=not physics).to(DEVICE)
    if not physics:                       # ablation: no physical terms in the loss either
        lam_e = lam_n = 0.0
    lam_t = 1e-3 if physics else 0.0
    nb = max(1, len(starts) // bs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb)
    Xt, Rt = torch.from_numpy(Xn).to(DEVICE), torch.from_numpy(raw).to(DEVICE)
    yt = torch.from_numpy(np.nan_to_num(y, nan=-1.0)).to(DEVICE)
    vp = torch.from_numpy(valid.astype("float32")).to(DEVICE)
    wt = torch.ones(len(y), device=DEVICE) if w is None else torch.from_numpy(np.asarray(w, dtype=np.float32)).to(DEVICE)
    for ep in range(epochs):
        tot = 0.0
        perm = rng.permutation(len(starts))
        for b in range(nb):
            st = starts[perm[b * bs:(b + 1) * bs]]
            ix = torch.from_numpy(st[:, None] + np.arange(L)[None, :]).to(DEVICE)
            r = Rt[ix]
            p, resid, dT, N = model(Xt[ix], r)
            yy = yt[ix]
            m = (yy >= 0).float() * wt[ix]; m[:, :BURN] = 0
            bce = (nn.functional.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), yy.clamp(0, 1), reduction="none")
                   * m).sum() / m.sum().clamp(min=1)
            mp = vp[ix]; mp[:, :BURN] = 0
            e = ((resid ** 2) * mp).sum() / mp.sum().clamp(min=1)
            cl = (((N - r[..., 7]) ** 2) * r[..., 8]).sum() / r[..., 8].sum().clamp(min=1)
            loss = bce + lam_e * e + lam_n * cl + lam_t * (dT ** 2).mean()
            if hour is not None and lam_d > 0:
                # daily L1 term (the metric): whole days after the first (burn-in) day of the window
                nd = (L - 24) // 24
                lab = (yy[:, 24:24 + 24 * nd] >= 0).float().view(-1, nd, 24)
                pd_ = p[:, 24:24 + 24 * nd].reshape(-1, nd, 24)
                yd = yy[:, 24:24 + 24 * nd].clamp(min=0).reshape(-1, nd, 24)
                wd = wt[ix][:, 24:24 + 24 * nd].reshape(-1, nd, 24).mean(-1)
                full = (lab.sum(-1) >= 24).float() * wd
                l1d = ((pd_.sum(-1) - yd.sum(-1)).abs() * full).sum() / full.sum().clamp(min=1e-6)
                loss = loss + lam_d * l1d
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            sched.step()
            tot += loss.item()
        if verbose:
            print(f"  [pinn] epoch {ep + 1}/{epochs} loss {tot / nb:.4f}", flush=True)
    return model


@torch.no_grad()
def states(model, Xn, raw, sid, L=108, keep=(12, 96), batch=512):
    """Hourly latent physical states (columns STATE_NAMES) for every row; windows with 12 h of context."""
    model.eval()
    extra = model.ice or model.fog or model.salt                    # columns STATE_NAMES (+ EXTRA_STATES)
    ncol = len(STATE_NAMES) + (len(EXTRA_STATES) if extra else 0)
    out = np.zeros((len(Xn), ncol), dtype=np.float32)
    Xt, Rt = torch.from_numpy(Xn).to(DEVICE), torch.from_numpy(raw).to(DEVICE)
    step = keep[1] - keep[0]
    for s in pd.unique(sid):
        idx = np.where(sid == s)[0]
        n = len(idx)
        pad = np.concatenate([np.repeat(idx[:1], keep[0]), idx, np.repeat(idx[-1:], L)])
        ix = torch.from_numpy(np.stack([pad[s0:s0 + L] for s0 in range(0, n, step)])).to(DEVICE)
        chunks = []
        for i in range(0, len(ix), batch):
            r = Rt[ix[i:i + batch]]
            st = model(Xt[ix[i:i + batch]], r, full=True)
            lea = torch.log(r[..., 2].clamp(min=1e-3) / 0.6108)
            td = 237.3 * lea / (17.27 - lea)                                       # dew point of the air
            cols = [st["p"], st["dT"], st["Tl"] - td, st["RHl"], st["N"], st["W"], st["Ws"],
                    st["LE"], st["LEpot"], st["Rn"], st["H"]]
            if extra:
                cols += [st["Ice"], st["fice"], st["fog"], st["brine"]]
            chunks.append(torch.stack(cols, -1)[:, keep[0]:keep[1]])
        out[idx] = torch.cat(chunks).reshape(-1, ncol).cpu().numpy()[:n]
    model.train()
    return out
