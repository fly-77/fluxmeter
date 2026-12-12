"""Hot disk - sample - copper head - brass fluxmeter rod - cold disk, with a thin copper guard tube and PLA gasket.
Solids (rods, guard tube): 1-D fins along z. Gas: walk on spheres (conduction). Radiation: grey-diffuse, ray-traced."""
import json, pathlib, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np

# when frozen by PyInstaller the data files are unpacked next to the executable (or in _MEIPASS)
HERE = pathlib.Path(getattr(sys, "_MEIPASS", pathlib.Path(__file__).parent))
SIGMA, RAYS, BATCH = 5.670374e-8, 20000, 4
TEXT = ("mode", "radiation", "ckind", "guard", "map", "shape")

def solve(p):
    rng = np.random.default_rng(1)
    mm = lambda n: p[n] / 1000
    L = [mm("Ls"), mm("Lcu"), mm("Lbr")]
    a = [mm("ds") / 2, mm("dcu") / 2, mm("dbr") / 2]
    # Sample cross-section. Axial conduction uses the true area A_s. The gas sees an equivalent radius a[0]
    # (logarithmic capacity of the section) and radiation an equivalent radius a_rad0 (same perimeter).
    rect = p.get("shape", "cyl") == "rect"
    if rect:
        sx, sy = mm("sx"), mm("sy")
        ratio = min(sx, sy) / max(sx, sy)
        a_rad0 = (sx + sy) / np.pi
        a[0] = a_rad0 * min(0.925, 0.785 + 0.794 * max(ratio - 0.33, 0.0))
        A_s = sx * sy
        if 0.5 * np.hypot(sx, sy) > min(mm("dh") / 2, a[1]) + 1e-12:
            raise ValueError("the rectangular sample must fit inside the heater and the copper head")
    else:
        a_rad0, A_s = a[0], np.pi * a[0] ** 2
    R, rh, rc, s1, s2, cell = mm("D") / 2, mm("dh") / 2, mm("dc") / 2, mm("s1"), mm("s2"), mm("cell")
    Th, Tw, ka = p["Th"], p["Tw"], p["ka"]
    absent = p["mode"] == "nosample"                        # calibration run: no sample in the gap
    ends = np.cumsum([0] + L); Z = ends[-1]
    walks, guard = int(p["walks"]) // BATCH, p["guard"] != "off"
    rg, tg, tp = mm("dg") / 2, mm("tg"), mm("tpla")
    zg0 = ends[1] + mm("gstart"); zg1 = zg0 + mm("glen")
    hh, rs_, ts, kabs = mm("hh"), mm("dslab") / 2, mm("tslab"), p["kabs"]
    zmin = -(hh + mm("gtop"))
    if not (min(L + a) > 0 and (absent or a[0] <= rh) and rh < R and a[2] <= rc < R and max(a) < R and 0.5e-3 <= cell <= 5e-3
            and 0 < s1 < s2 < L[1] + L[2] and 100 <= walks <= 5000 and p["clam"] > 0 and rh < rs_ < R and 0 < ts <= hh and mm("gtop") > 0 and kabs > 0):
        raise ValueError("check: rod <= disk < cavity, 0 < s1 < s2 < head + rod, cell 0.5-5 mm, walks 400-20000")
    if guard and not (a[1] < rg - tp / 2 and rg + tp / 2 < R and mm("gstart") > 0 and zg1 < Z):
        raise ValueError("guard tube must lie between head and wall and end above the cold disk")
    # rod nodes (on the interfaces) and guard nodes (at both tube ends)
    z, seg = [ends[1] if absent else 0.0], []
    for k in range(3):
        if absent and k == 0: continue
        n = max(4, int(np.ceil(L[k] / cell)))
        z += list(np.linspace(ends[k], ends[k + 1], n + 1)[1:]); seg += [k] * n
    z, seg, N = np.array(z), np.array(seg), len(z) - 1
    Mg = max(4, int(np.ceil(mm("glen") / (3 * cell)))) if guard else -1
    zgn = np.linspace(zg0, zg1, Mg + 1) if guard else np.array([])
    iS0 = N + 1 + Mg + 1                                    # slab nodes follow the guard nodes
    Ms = max(6, int(np.ceil((rs_ - rh) / (cell / 2))))
    rsn = np.linspace(rh, rs_, Ms + 1)
    edge_s = np.r_[rh, (rsn[1:] + rsn[:-1]) / 2, rs_]
    NT = iS0 + Ms + 1
    iTh, iTc, iTw = NT, NT + 1, NT + 2
    edge = np.r_[z[0], (z[1:] + z[:-1]) / 2, Z]
    edge_g = np.r_[zg0, (zgn[1:] + zgn[:-1]) / 2, zg1] if guard else None

    r_in = 0.0 if absent else a[0]

    def make_faces(a_):
        r_in_ = 0.0 if absent else a_[0]
        F = [(1, 0, r_in_, rh, 1, "ehd", "heater", 2)] if r_in_ < rh else []
        F += [(0, rh, -hh, -ts, 1, "ehd", "heater", 3), (1, -hh, 0, rh, -1, "ehd", "heater", 3),
              (1, 0, rh, rs_, 1, "eabs", "slab", Ms), (1, -ts, rh, rs_, -1, "eabs", "slab", Ms),
              (0, rs_, -ts, 0, 1, "eabs", "slab", 1)]
        if absent: F.append((1, ends[1], 0.0, a_[1], -1, "ecu", "solid", 3))    # exposed top face of the head
        for k, name in enumerate(("es", "ecu", "ebr")):
            if absent and k == 0: continue
            F.append((0, a_[k], ends[k], ends[k + 1], 1, name, "solid", max(3, int(L[k] / (3 * cell)))))
        for k in (0, 1):
            if a_[k] != a_[k + 1] and not (absent and k == 0):
                big = k + 1 if a_[k + 1] > a_[k] else k
                F.append((1, ends[k + 1], min(a_[k:k + 2]), max(a_[k:k + 2]), -1 if big > k else 1,
                          ("es", "ecu", "ebr")[big], "solid", 3))
        F += [(1, Z, a_[2], rc, -1, "ecd", "cold", 2), (1, Z, rc, R, -1, "ecr", "cring", 6),
              (1, zmin, 0, R, 1, "ew", "wall", 8),
              (0, R, zmin, Z, -1, "ew", "wall", max(20, int((Z - zmin) / (4 * cell))))]
        if guard:
            for sgn in (1, -1):                                  # thin shells: outer and inner face
                F.append((0, rg + sgn * tg / 2, zg0, zg1, sgn, "eg", "guard", Mg))
                F.append((0, rg + sgn * tp / 2, zg1, Z, sgn, "epla", "gasket", 3))
        return F

    F = make_faces(a)                               # surfaces seen by the gas
    Frad = make_faces([a_rad0, a[1], a[2]])         # surfaces seen by radiation

    def share(r, rd, kind, lam):
        s = np.clip(r - rd, 0, R - rd)
        if kind == "exp":
            e = np.exp(-(R - rd) / lam)
            return (np.exp(-s / lam) - e) / (1 - e)
        return 1 - s / (R - rd)
    fb = float(share(rg, rc, p["ckind"], mm("clam")))         # ring temperature under the gasket

    def walk(r0, z0, n):
        """Boundary weights per start point: nodes, then hot, cold, wall."""
        W = np.zeros((len(r0), NT + 3))
        x = np.repeat(np.c_[r0, 0 * r0, z0], n, axis=0)
        who = np.repeat(np.arange(len(r0)), n)
        add = lambda i, col, v: np.add.at(W, (i, col), v / n)
        eps = 1e-3 * min(a)
        while len(x):
            rho, zz = np.hypot(x[:, 0], x[:, 1]), x[:, 2]
            D = np.array([np.hypot((zz if pl else rho) - pos,
                          np.maximum(0, np.maximum(lo - (rho if pl else zz), (rho if pl else zz) - hi)))
                          for pl, pos, lo, hi, *_ in F])
            d = D.min(0); done = d < eps
            if done.any():
                face, w, r_, z_ = D[:, done].argmin(0), who[done], rho[done], np.clip(zz[done], zmin, Z)
                for f, (pl, pos, lo, hi, _, _, typ, _) in enumerate(F):
                    m = face == f
                    if not m.any(): continue
                    if typ == "solid":
                        zb = np.full(m.sum(), pos) if pl else z_[m]
                        j = np.clip(np.searchsorted(z, zb, side="right") - 1, 0, N - 1)
                        t = np.clip((zb - z[j]) / (z[j + 1] - z[j]), 0, 1)
                        add(w[m], j, 1 - t); add(w[m], j + 1, t)
                    elif typ == "guard":
                        j = np.clip(np.searchsorted(zgn, z_[m], side="right") - 1, 0, Mg - 1)
                        t = np.clip((z_[m] - zgn[j]) / (zgn[j + 1] - zgn[j]), 0, 1)
                        add(w[m], N + 1 + j, 1 - t); add(w[m], N + 2 + j, t)
                    elif typ == "gasket":
                        t = np.clip((z_[m] - zg1) / (Z - zg1), 0, 1)
                        add(w[m], iS0 - 1, 1 - t); add(w[m], iTc, t * fb); add(w[m], iTw, t * (1 - fb))
                    elif typ == "slab":
                        if pl:
                            j = np.clip(np.searchsorted(rsn, r_[m], side="right") - 1, 0, Ms - 1)
                            t = np.clip((r_[m] - rsn[j]) / (rsn[j + 1] - rsn[j]), 0, 1)
                            add(w[m], iS0 + j, 1 - t); add(w[m], iS0 + j + 1, t)
                        else:
                            add(w[m], iS0 + Ms, 1.0)
                    elif typ in ("heater", "cold", "wall"):
                        add(w[m], {"heater": iTh, "cold": iTc, "wall": iTw}[typ], 1.0)
                    else:
                        s = share(r_[m], rc, p["ckind"], mm("clam"))
                        add(w[m], iTc, s); add(w[m], iTw, 1 - s)
                x, who, d = x[~done], who[~done], d[~done]
            v = rng.normal(size=x.shape)
            x = x + d[:, None] * v / np.linalg.norm(v, axis=1, keepdims=True)
        return W

    # gas patches on the solids: (row, part, start r, start z, conductance)
    delta, P_ = 0.2 * min(a), []
    for i in range(N + 1):
        for k in range(3):
            lo, hi = max(edge[i], ends[k]), min(edge[i + 1], ends[k + 1])
            if hi > lo:
                P_.append((i, k, a[k] + delta, (lo + hi) / 2, 2 * np.pi * ka * (hi - lo) / np.log1p(delta / a[k])))
    for pl, pos, lo, hi, sgn, name, typ, _ in F:
        if pl and typ == "solid":
            i, e = int(np.argmin(abs(z - pos))), np.linspace(lo, hi, 4)
            for r1, r2 in zip(e[:-1], e[1:]):
                P_.append((i, ("es", "ecu", "ebr").index(name), (r1 + r2) / 2, pos + sgn * delta,
                           ka * np.pi * (r2 ** 2 - r1 ** 2) / delta))
    if guard:
        for j in range(Mg + 1):
            for sgn in (1, -1):
                rs, zl, zh = rg + sgn * tg / 2, edge_g[j], edge_g[j + 1]
                P_.append((N + 1 + j, 3, rs + sgn * delta, (zl + zh) / 2,
                           2 * np.pi * ka * (zh - zl) / abs(np.log1p(sgn * delta / rs))))
    def planar(row, part_, lo, hi, zpos, sgn, col=None):      # flat annulus, three patches
        e = np.linspace(lo, hi, 4)
        for r1, r2 in zip(e[:-1], e[1:]):
            P_.append((row, part_, (r1 + r2) / 2, zpos + sgn * delta, ka * np.pi * (r2 ** 2 - r1 ** 2) / delta))
    if r_in < rh: planar(iTh, 4, r_in, rh, 0.0, 1)
    planar(iTh, 4, 0.0, rh, -hh, -1)
    for zl, zh in zip(np.linspace(-hh, -ts, 4)[:-1], np.linspace(-hh, -ts, 4)[1:]):
        P_.append((iTh, 4, rh + delta, (zl + zh) / 2, 2 * np.pi * ka * (zh - zl) / np.log1p(delta / rh)))
    for k in range(Ms + 1):
        for zpos, sgn in ((-ts, -1), (0.0, 1)):
            r1, r2 = edge_s[k], edge_s[k + 1]
            P_.append((iS0 + k, 5, (r1 + r2) / 2, zpos + sgn * delta, ka * np.pi * (r2 ** 2 - r1 ** 2) / delta))
    P_.append((NT - 1, 5, rs_ + delta, -ts / 2, 2 * np.pi * ka * ts / np.log1p(delta / rs_)))
    own, part, pr, pz, g = (np.array(c) for c in zip(*P_))
    batches = [walk(pr, pz, walks) for _ in range(BATCH)]

    def gas_matrix(W):
        M = -g[:, None] * W
        M[np.arange(len(g)), own] += g
        return M

    # radiation elements
    rad = p["radiation"] == "on"
    E = []
    for f, face in enumerate(Frad):
        e = np.linspace(face[2], face[3], face[7] + 1)
        E += [(f, e[k], e[k + 1]) for k in range(face[7])]
    n_el = len(E)
    area = np.array([np.pi * (h * h - l * l) if Frad[f][0] else 2 * np.pi * Frad[f][1] * (h - l) for f, l, h in E])
    emis = np.clip([p[Frad[f][5]] for f, _, _ in E], 1e-4, 1)
    Pn = np.zeros((NT, n_el)); fixed = np.zeros((3, n_el))
    s_rows = np.zeros(1)
    for j, (f, lo, hi) in enumerate(E):
        pl, pos, typ = Frad[f][0], Frad[f][1], Frad[f][6]
        if typ == "solid" and not pl:
            Pn[:N + 1, j] = np.clip(np.minimum(edge[1:], hi) - np.maximum(edge[:-1], lo), 0, None) / (hi - lo)
        elif typ == "solid":
            Pn[np.argmin(abs(z - pos)), j] = 1
        elif typ == "guard":
            Pn[N + 1:iS0, j] = np.clip(np.minimum(edge_g[1:], hi) - np.maximum(edge_g[:-1], lo), 0, None) / (hi - lo)
        elif typ == "gasket":
            t = ((lo + hi) / 2 - zg1) / (Z - zg1)
            Pn[iS0 - 1, j], fixed[1, j], fixed[2, j] = 1 - t, t * fb, t * (1 - fb)
        elif typ == "slab":
            if pl:
                o1, o2 = np.maximum(lo, edge_s[:-1]), np.minimum(hi, edge_s[1:])
                Pn[iS0:, j] = np.clip(o2 ** 2 - o1 ** 2, 0, None) / (hi ** 2 - lo ** 2)
            else:
                Pn[NT - 1, j] = 1
        elif typ == "heater":
            fixed[0, j] = 1
        elif typ == "cring":
            s = share((lo + hi) / 2, rc, p["ckind"], mm("clam"))
            fixed[1, j], fixed[2, j] = s, 1 - s
        else:
            fixed[{"cold": 1, "wall": 2}[typ], j] = 1
    Pl = Pn.copy()
    for j, (f, _, _) in enumerate(E):
        if Frad[f][6] == "gasket": Pl[:, j] = 0
    if rad:
        VF = np.zeros((n_el, n_el))
        for i, (f, lo, hi) in enumerate(E):
            pl, pos, sgn = Frad[f][0], Frad[f][1], Frad[f][4]
            u, v, w = rng.random((3, RAYS))
            s_, phi, c = np.sqrt(u), 2 * np.pi * v, np.sqrt(1 - u)
            o = np.zeros((RAYS, 3))
            if pl:
                o[:, 0] = np.sqrt(lo * lo + w * (hi * hi - lo * lo)); o[:, 2] = pos + sgn * 1e-9
                d = np.c_[s_ * np.cos(phi), s_ * np.sin(phi), sgn * c]
            else:
                o[:, 0] = pos + sgn * 1e-9; o[:, 2] = lo + w * (hi - lo)
                d = np.c_[sgn * c, s_ * np.cos(phi), s_ * np.sin(phi)]
            T = np.full((len(Frad), RAYS), np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                A2, B2 = (d[:, :2] ** 2).sum(1), 2 * (o[:, :2] * d[:, :2]).sum(1)
                C2 = (o[:, :2] ** 2).sum(1)
                for k, (q, x0, l, h, *_) in enumerate(Frad):
                    if q:
                        t = (x0 - o[:, 2]) / d[:, 2]
                        y = np.hypot(o[:, 0] + t * d[:, 0], o[:, 1] + t * d[:, 1])
                        T[k] = np.where((t > 0) & (y >= l) & (y <= h), t, np.inf)
                    else:
                        root = np.sqrt(B2 ** 2 - 4 * A2 * (C2 - x0 ** 2))
                        for sign in (1, -1):
                            t = (-B2 + sign * root) / (2 * A2)
                            y = o[:, 2] + t * d[:, 2]
                            T[k] = np.where((t > 0) & (y >= l) & (y <= h) & (t < T[k]), t, T[k])
            hit, t = T.argmin(0), T.min(0)
            ok = np.isfinite(t)
            pt = o[ok] + t[ok, None] * d[ok]
            rr, zz = np.hypot(pt[:, 0], pt[:, 1]), pt[:, 2]
            for j, (fj, l, h) in enumerate(E):
                y = rr if Frad[fj][0] else zz
                VF[i, j] = np.count_nonzero((hit[ok] == fj) & (y >= l) & (y < h)) / RAYS
        ar = np.maximum(area, 1e-15)
        G = ar[:, None] * VF; G = (G + G.T) / 2
        for _ in range(2000):
            c = np.sqrt(ar / np.maximum(G.sum(1), 1e-30)); G *= np.outer(c, c)
            if abs(c - 1).max() < 1e-12: break
        VF = G / ar[:, None]
        Q = (area * emis)[:, None] * (np.eye(n_el) - VF @ np.linalg.solve(
             np.eye(n_el) - (1 - emis)[:, None] * VF, np.diag(emis)))
    ks_of = lambda ks: np.array([ks, p["kcu"], p["kbr"]])[seg] * np.array([A_s, np.pi * a[1] ** 2, np.pi * a[2] ** 2])[seg] / np.diff(z)
    gg = p["kcu"] * 2 * np.pi * rg * tg / np.diff(zgn) if guard else None
    gk = N + 1 + np.arange(Mg + 1)
    sk = iS0 + np.arange(Ms + 1)
    gs = kabs * np.pi * (rsn[1:] + rsn[:-1]) * ts / np.diff(rsn)

    def state(ks, Tc, Gm):
        bc = np.array([Th, Tc, Tw])
        Gr = ks_of(ks)
        Gn = np.zeros((NT, NT + 3)); sel = own < NT; np.add.at(Gn, own[sel], Gm[sel])
        T = np.r_[np.linspace(Th, Tc, N + 1), np.full(NT - N - 1, Tw)]
        free = np.r_[np.arange(0 if absent else 1, N), np.arange(N + 1, NT)]
        for _ in range(40):
            M, b = np.zeros((NT, NT)), np.zeros(NT)
            M[free] = -Gn[free, :NT]; b[free] = Gn[free, NT:] @ bc
            i = np.arange(N)
            M[i, i] -= Gr[i]; M[i, i + 1] += Gr[i]; M[i + 1, i + 1] -= Gr[i]; M[i + 1, i] += Gr[i]
            if guard:
                M[gk[1:], gk[:-1]] += gg; M[gk[1:], gk[1:]] -= gg
                M[gk[:-1], gk[1:]] += gg; M[gk[:-1], gk[:-1]] -= gg
            M[sk[1:], sk[:-1]] += gs; M[sk[1:], sk[1:]] -= gs
            M[sk[:-1], sk[1:]] += gs; M[sk[:-1], sk[:-1]] -= gs
            qe = np.zeros(n_el)
            if rad:
                Te = Pn.T @ T + fixed.T @ bc + 273.15
                qe = Q @ (SIGMA * Te ** 4)
                h = Pl @ (4 * emis * SIGMA * area * Te ** 3)
                M[free, free] -= h[free]; b[free] += (Pl @ qe)[free] - h[free] * T[free]
            M[iS0] = 0; M[iS0, iS0] = 1; b[iS0] = Th              # slab touches the heater
            M[N] = 0; M[N, N] = 1; b[N] = Tc
            if not absent: M[0] = 0; M[0, 0] = 1; b[0] = Th
            if p["guard"] == "measured":
                M[N + 1] = 0; M[N + 1, N + 1] = 1; b[N + 1] = p["Tg"]
            new = np.linalg.solve(M, b)
            change = abs(new - T).max(); T = new
            if change < 1e-7: break
        return T, qe, Gr, Gn @ np.r_[T, bc]

    sens = lambda T: np.interp([ends[1] + s1, ends[1] + s2], z, T[:N + 1])

    def solve_Tc(ks, T2, Gm):                 # cold-disk temperature that reproduces T2
        x0, x1 = T2, T2 - 5
        f0, f1 = (sens(state(ks, x, Gm)[0])[1] - T2 for x in (x0, x1))
        for _ in range(8):
            if abs(f1) < 1e-8: break
            x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
            f1 = sens(state(ks, x1, Gm)[0])[1] - T2
        return x1

    def fit(T1, T2, Gm):
        def match(ks):
            x1 = solve_Tc(ks, T2, Gm)
            return x1, sens(state(ks, x1, Gm)[0])[0] - T1
        lo, hi = -1.0, 3.0
        flo, fhi = match(10 ** lo)[1], match(10 ** hi)[1]
        if flo * fhi > 0:
            raise ValueError(f"no sample k fits: T1 must lie between {flo + T1:.3f} and {fhi + T1:.3f} C")
        for _ in range(30):
            mid = (lo + hi) / 2
            if match(10 ** mid)[1] * flo > 0: lo = mid
            else: hi = mid
        return 10 ** lo, match(10 ** lo)[0]

    mats = [gas_matrix(W) for W in batches]; Gm = sum(mats) / BATCH
    inverse = p["mode"] == "inverse"
    out = {"inverse": inverse}
    if inverse:
        ks, Tc = fit(p["T1"], p["T2"], Gm)
        out["err"] = float(np.std([fit(p["T1"], p["T2"], m)[0] for m in mats], ddof=1) / BATCH ** 0.5)
        out["sens"] = [[n, float(fit(p["T1"] + d1, p["T2"] + d2, Gm)[0] - ks)]
                       for n, d1, d2 in (("T1", 0.01, 0), ("T2", 0, 0.01))]
    elif absent:
        ks, Tc = 1.0, solve_Tc(1.0, p["T2"], Gm)
    else:
        ks, Tc = p["ks"], p["Tc"]
        if ks <= 0: raise ValueError("sample k must be > 0")
    T, qe, G, qnode = state(ks, Tc, Gm)
    Tr = T[:N + 1]; T1, T2 = sens(T)
    full = np.r_[T, Th, Tc, Tw]
    flow = lambda zz: 1000 * float((G * -np.diff(Tr))[max(0, min(np.searchsorted(z, zz, "right") - 1, N - 1))])
    qgas = Gm @ full
    parts = []
    for k, (name, en) in enumerate((("Sample", "es"), ("Copper head", "ecu"), ("Brass rod", "ebr"), ("Guard tube", "eg"), ("Heater", "ehd"), ("ABS slab", "eabs"))):
        if (k == 3 and not guard) or (k == 0 and absent): continue
        sel = np.array([F[f][5] == en for f, _, _ in E])
        parts.append([name, 1000 * float(qgas[part == k].sum()), 1000 * float(qe[sel].sum())])
    is_t = lambda t: np.array([F[f][6] == t for f, _, _ in E])
    hp = dict(rod=0.0 if absent else flow(0), gas=1000 * float(qgas[part == 4].sum()), rad=1000 * float(qe[is_t("heater")].sum()),
              slab=1000 * float(qnode[iS0:].sum() + qe[is_t("slab")].sum()))
    hp["power"] = sum(hp.values()); out["heater"] = hp
    out["radsum"] = 1000 * float(qe.sum())
    out["shape"] = dict(rect=rect, A_mm2=1e6 * A_s, a_gas=1000 * a[0], a_rad=1000 * a_rad0)
    Qn = p["kbr"] * np.pi * a[2] ** 2 * (T1 - T2) / (s2 - s1)
    Ttop = T1 + (T1 - T2) * s1 / (s2 - s1)
    knaive = Qn * L[0] / (A_s * (Th - Ttop))
    Rx = L[0] / A_s * (1 / ks - 1 / p["kref"])

    def radial(title, spec):
        series = []
        for name, zz, r0 in spec:
            r = np.linspace(r0, R, 28)
            if guard and zg0 < zz < zg1:
                r = np.r_[np.linspace(r0, rg - tg / 2 - 2e-4, 12), np.linspace(rg + tg / 2 + 2e-4, R, 16)]
            y = walk(r, 0 * r + zz, 1500) @ full
            series.append(dict(name=name, x=(1000 * r).tolist(), y=y.tolist()))
        return dict(title=title, series=series)
    zs = ends[0]
    rs_s = np.linspace(a[0] + 2e-4, R, 28)
    out_hot = dict(title="Radial profile at the hot end: heater face, ABS slab lower surface, and the gas 0.5 mm below", series=[
        dict(name="solid surface", x=(1000 * np.r_[a[0], rh, rsn]).tolist(), y=np.r_[Th, Th, T[iS0:]].tolist()),
        dict(name="gas 0.5 mm below", x=(1000 * rs_s).tolist(), y=(walk(rs_s, 0 * rs_s + 5e-4, 1500) @ full).tolist())])
    fl = ends[1] + s1 + (s2 - s1) * np.array([0, 1 / 3, 1 / 2, 1])
    out["radials"] = [
        (radial("Radial gas temperature in the empty gap (no sample)", [(n, 1e-4 + f * (L[0] - 2e-4), 2e-4) for n, f in
               (("top", .02), ("middle", .5), ("bottom", .98))]) if absent else
         radial("Radial gas temperature: sample", [(n, 1e-4 + f * (L[0] - 2e-4), a[0]) for n, f in
               (("top edge", 0), ("1/3 from top", 1 / 3), ("middle", .5), ("2/3 from top", 2 / 3), ("bottom edge", 1))])),
        radial("Radial gas temperature: fluxmeter",
               [("head top rim", ends[1] + 5e-5, a[1])] + [(n, zz, a[2] if zz > ends[2] else a[1]) for n, zz in
                zip(("T1", "1/3 between sensors", "middle between sensors", "T2"), fl)])]
    out["radials"].insert(0, out_hot)
    if guard:
        out["radials"].append(radial("Radial gas temperature at the guard tube ends",
                                     [("tube top edge", zg0 + 5e-4, a[1]), ("tube bottom edge", zg1 - 5e-4, a[2])]))
        out["gprofile"] = [dict(name="guard tube", x=(1000 * (zgn - ends[1])).tolist(), y=T[N + 1:iS0].tolist())]
        out.update(gtop=float(T[N + 1]), gbot=float(T[iS0 - 1]), gnet=1000 * float(qnode[N + 1:iS0].sum() + sum(
            qe[j] for j, (f, _, _) in enumerate(E) if F[f][6] == "guard")))
    if p["map"] == "on":
        nr, nz = int(p["nr"]), int(p["nz"])
        rr, zzg = (np.arange(nr) + .5) * R / nr, zmin + (np.arange(nz) + .5) * (Z - zmin) / nz
        r_, z_ = (v.ravel() for v in np.meshgrid(rr, zzg))
        si = np.clip(np.searchsorted(ends, z_, "right") - 1, 0, 2)
        solid = (r_ < np.array(a)[si]) & (z_ >= z[0])
        in_h = (r_ < rh) & (z_ > -hh) & (z_ < 0)
        in_s = (r_ >= rh) & (r_ < rs_) & (z_ > -ts) & (z_ < 0)
        wall = guard & (abs(r_ - rg) < np.where(z_ >= zg1, tp, tg) / 2 + 1e-9) & (z_ > zg0)
        val = np.full(len(r_), np.nan); gas = ~(solid | wall | in_h | in_s)
        val[gas] = walk(r_[gas], z_[gas], int(p["mapwalks"])) @ full
        val[solid] = np.interp(z_[solid], z, Tr)
        val[in_h] = Th; val[in_s] = np.interp(r_[in_s], rsn, T[iS0:])
        out["map"] = dict(r=(1000 * rr).tolist(), z=(1000 * zzg).tolist(), R=1000 * R, Z=1000 * (Z - zmin), z0=1000 * zmin,
                          v=[[None if np.isnan(x) else round(float(x), 3) for x in row] for row in val.reshape(nz, nr)],
                          faces=[[int(f[0]), 1000 * float(f[1]), 1000 * float(f[2]), 1000 * float(f[3])] for f in F])
    out.update(k=None if absent else float(ks), Tc=float(Tc), T1=float(T1), T2=float(T2), Ttop=float(np.interp(ends[1], z, Tr)),
        Ttop_lin=float(Ttop), Qn=1000 * float(Qn), knaive=None if absent else float(knaive), Rx=float(Rx), parts=parts, guard=guard,
        absent=absent, dh=1000 * 2 * rh,
        flows=[["Into head top face (gas and radiation only)" if absent else "Into sample (hot end)", flow(ends[1] if absent else 0)],
               ["Into copper top face", flow(ends[1] - 1e-6)],
               ["Brass rod at T1", flow(ends[1] + s1)], ["Brass rod at T2", flow(ends[1] + s2)],
               ["Into cold disk (rod end)", flow(Z - 1e-6)]],
        stack=[dict(name="stack", x=(1000 * z).tolist(), y=Tr.tolist())],
        meter=[dict(name="head + rod", x=(1000 * (z - ends[1]))[z >= ends[1] - 1e-9].tolist(), y=Tr[z >= ends[1] - 1e-9].tolist())],
        marks=[["T1", p["s1"], float(T1)], ["T2", p["s2"], float(T2)]])
    return out

def make_report(data):
    """Word report from the page contents (needs: pip install python-docx)."""
    import base64, io, datetime
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_heading(data.get("title", "Sample and fluxmeter model"), 0)
    doc.add_paragraph(datetime.datetime.now().strftime("Created %Y-%m-%d %H:%M"))
    doc.add_heading("Inputs", 1)
    rows = data["inputs"]
    t = doc.add_table(rows=(len(rows) + 1) // 2, cols=4); t.style = "Table Grid"
    for k, (label, value) in enumerate(rows):
        c = t.rows[k // 2].cells
        c[2 * (k % 2)].text, c[2 * (k % 2) + 1].text = label, str(value)
    doc.add_heading("Results", 1)
    for b in data["blocks"]:
        if b["t"] == "h":
            doc.add_heading(b["x"], 2)
        elif b["t"] == "p":
            doc.add_paragraph(b["x"])
        elif b["t"] == "table":
            t = doc.add_table(rows=len(b["rows"]), cols=len(b["rows"][0])); t.style = "Table Grid"
            for i, row in enumerate(b["rows"]):
                for j, v in enumerate(row):
                    t.rows[i].cells[j].text = v
        elif b["t"] == "img":
            doc.add_picture(io.BytesIO(base64.b64decode(b["data"].split(",", 1)[1])), width=Inches(b.get("w", 6)))
    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()

def calibrate(p):
    """Fit the effective heater diameter to T1 of a no-sample run (cold-disk temperature fitted from T2).
    T1 is modelled at five diameters, a straight line is fitted, and the diameter uncertainty is
    sigma(T1) / slope. A large uncertainty means the run cannot determine the diameter."""
    q = dict(p, mode="nosample")
    lo, hi = 0.5 * p["dh"], 2 * (p["dslab"] / 2 - 0.3)
    if hi <= lo: raise ValueError("slab diameter too small for the calibration range")
    run = lambda d, m="off": solve(dict(q, dh=float(d), map=m))
    grid = np.linspace(lo, hi, 5)
    T1m = np.array([run(d)["T1"] for d in grid])
    slope, icpt = np.polyfit(grid, T1m, 1)
    d = (p["T1"] - icpt) / slope if slope > 0 else float("nan")
    if not (lo <= d <= hi):
        raise ValueError(f"no heater diameter between {lo:.1f} and {hi:.1f} mm reproduces T1 = {p['T1']:.3f} C: the model gives "
                         f"{T1m.min():.3f} to {T1m.max():.3f} C (slope {1000 * slope:.2f} mK per mm). Check the temperatures, "
                         "guard and wall inputs; a mismatch this size is probably not caused by the heater.")
    r = run(d, p["map"])
    r.update(calibrate=True, dh_fit=float(d), slope=float(slope), dh_unc=float(p["sigT"] / slope),
             T1_resid=float(r["T1"] - p["T1"]))
    return r

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # keep the console quiet (and safe without a console)
        pass

    def do_POST(self):
        code, kind, extra = 200, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", {}
        try:
            body = make_report(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            extra = {"Content-Disposition": 'attachment; filename="fluxmeter_report.docx"'}
        except ImportError:
            code, kind, body = 501, "application/json", json.dumps({"error": "run: pip install python-docx"}).encode()
        except Exception as e:
            code, kind, body = 400, "application/json", json.dumps({"error": str(e)}).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        for k, v in extra.items(): self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        code, kind = 200, "application/json"
        if url.path == "/quit":
            body = b'{"bye": true}'
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        elif url.path == "/":
            body, kind = (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
        elif url.path == "/solve":
            try:
                p = {n: v[0] if n in TEXT else float(v[0]) for n, v in parse_qs(url.query).items()}
                body = json.dumps(calibrate(p) if p["mode"] == "calibrate" else solve(p)).encode()
            except (KeyError, ValueError) as e:
                code, body = 400, json.dumps({"error": str(e)}).encode()
        else:
            code, body = 404, b"{}"
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)

def main():
    for port in list(range(8000, 8011)) + [0]:             # first free port from 8000, else any free port
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Open {url}  (Ctrl+C or the Quit button in the page stops the program)")
    threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
