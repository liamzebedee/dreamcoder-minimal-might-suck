# mc_sim.py — DSL, CPU interpreter, batched GPU simulator, targets,
# templates, mutation.  No moderngl here.  Imported by mc_learn + the UI.

import os, sys, math, random, time, threading, ctypes, pickle
import numpy as np
import torch, torch.nn as nn

SEED = 0
for i, a in enumerate(sys.argv):
    if a == "--seed":
        SEED = int(sys.argv[i + 1])
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# always log training to the console, unbuffered
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
_T0 = time.time()
def log(msg):
    print("[%6.1fs] %s" % (time.time() - _T0, msg), flush=True)

# sanity-check toggles (hardcoded, no CLI)
USE_RECOG  = True
USE_STITCH = True
USE_DREAMS = True

G   = 32          # world is G^3
C   = G // 2      # centered origin / seed
TICKS = 40        # simulation budget
P   = 48          # population per target
ITERS = 6         # wake-sleep iterations
GENS  = 5         # evolution generations per wake

# ============================================================================

# 1. DSL — closed vocab, fully typed at generation time
# ============================================================================
# Types: 'f' float, 'b' bool, 's' statement.
# Slots: b0..b3 (bool), i0..i3 (int-as-float), f0..f3 (float).  g0..g3 grads.
BSLOTS = ["b0", "b1", "b2", "b3"]
ISLOTS = ["i0", "i1", "i2", "i3"]
FSLOTS = ["f0", "f1", "f2", "f3"]
SLOTS  = BSLOTS + ISLOTS + FSLOTS                 # index == channel in state tensor
SLOT_IX = {s: i for i, s in enumerate(SLOTS)}
SLOT_TY = {s: ("b" if s in BSLOTS else "f") for s in SLOTS}
GRADS  = ["g0", "g1", "g2", "g3"]
GRAD_IX = {g: i for i, g in enumerate(GRADS)}
DIRS   = ["+x", "-x", "+y", "-y", "+z", "-z"]
DIR_OFF = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
           "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
_D2S = {"+x": "px", "-x": "nx", "+y": "py", "-y": "ny", "+z": "pz",
        "-z": "nz"}
ARITH = ["+", "-", "*"]
CMP   = ["=", "<", ">", "<=", ">="]

# AST = nested tuples.  Expression nodes return 'f' or 'b'; statement nodes 's'.
#   ('c', v)            v in {0.0,1.0,-1.0}              -> f
#   ('c', True/False)                                    -> b
#   ('seed',)           is-seed                          -> b
#   ('get', slot)                                        -> slot type
#   ('read', g)                                          -> f
#   (op, a, b)  op in ARITH                              -> f
#   (op, a, b)  op in CMP                                 -> b (args f)
#   ('and'|'or', a, b) / ('not', a)                       -> b
#   ('set!', slot, e)                                     -> s
#   ('emit', g, fe)                                       -> s
#   ('rep', dir)                                          -> s
#   ('if', c, s1, s2) / ('when', c, s) / ('begin', [..])  -> s

def ty_of(n):
    h = n[0]
    if h == "#":   return "?"          # unfilled abstraction hole
    if h == "c":   return "b" if isinstance(n[1], bool) else "f"
    if h == "seed": return "b"
    if h == "get": return SLOT_TY.get(n[1], "?")
    if h == "read": return "f"
    if h == "nbr": return "b"
    if h in ARITH: return "f"
    if h in CMP or h in ("and", "or", "not"): return "b"
    return "s"

# ---- typed random generation -----------------------------------------------
def gen_expr(t, d):
    """Generate an expression of type t ('f' or 'b'), depth budget d."""
    leaves = []
    if t == "f":
        leaves = [("c", 0.0), ("c", 1.0), ("c", -1.0)] + \
                 [("get", s) for s in ISLOTS + FSLOTS] + \
                 [("read", g) for g in GRADS]
    else:
        leaves = [("c", True), ("c", False), ("seed",)] + \
                 [("get", s) for s in BSLOTS] + \
                 [("nbr", dr) for dr in DIRS]
    if d <= 1 or random.random() < 0.45:
        return random.choice(leaves)
    if t == "f":
        op = random.choice(ARITH)
        return (op, gen_expr("f", d - 1), gen_expr("f", d - 1))
    # bool: comparison, logic, or leaf
    r = random.random()
    if r < 0.5:
        return (random.choice(CMP), gen_expr("f", d - 1), gen_expr("f", d - 1))
    if r < 0.75:
        return (random.choice(["and", "or"]), gen_expr("b", d - 1),
                gen_expr("b", d - 1))
    if r < 0.9:
        return ("not", gen_expr("b", d - 1))
    return random.choice(leaves)

def gen_stmt(d):
    if d <= 1:
        kind = random.choice(["set", "rep", "emit"])
    else:
        kind = random.choice(["set", "rep", "emit", "if", "when", "begin"])
    if kind == "set":
        s = random.choice(SLOTS)
        return ("set!", s, gen_expr(SLOT_TY[s], d - 1))
    if kind == "rep":
        return ("rep", random.choice(DIRS))
    if kind == "emit":
        return ("emit", random.choice(GRADS), gen_expr("f", d - 1))
    if kind == "if":
        return ("if", gen_expr("b", d - 1), gen_stmt(d - 1), gen_stmt(d - 1))
    if kind == "when":
        return ("when", gen_expr("b", d - 1), gen_stmt(d - 1))
    n = random.randint(2, 3)
    return ("begin", [gen_stmt(d - 1) for _ in range(n)])

def gen_program(d=4):
    return ("begin", [gen_stmt(d) for _ in range(random.randint(1, 3))])

def size(n):
    if n[0] == "begin":
        return 1 + sum(size(c) for c in n[1])
    if n[0] in ("if", "when", "set!", "emit") or n[0] in ARITH or n[0] in CMP \
            or n[0] in ("and", "or", "not"):
        return 1 + sum(size(c) for c in n[1:] if isinstance(c, tuple))
    return 1

def subnodes(n):
    """Yield (node, type) for every sub-expression/statement."""
    yield n, ty_of(n)
    if n[0] == "begin":
        for c in n[1]:
            yield from subnodes(c)
    else:
        for c in n[1:]:
            if isinstance(c, tuple):
                yield from subnodes(c)

# ---- s-expression serialization (recognition + stitch + display) -----------
def to_sexpr(n):
    h = n[0]
    if h == "c":
        return {True: "true", False: "false"}.get(n[1],
               {0.0: "z", 1.0: "one", -1.0: "neg"}.get(n[1], str(n[1])))
    if h == "seed": return "is-seed"
    if h == "get":  return "(get %s)" % n[1]
    if h == "read": return "(read %s)" % n[1]
    if h == "nbr":  return "(nbr %s)" % _D2S[n[1]]
    if h == "rep":  return "(rep %s)" % _D2S[n[1]]
    if h == "set!": return "(set %s %s)" % (n[1], to_sexpr(n[2]))
    if h == "emit": return "(emit %s %s)" % (n[1], to_sexpr(n[2]))
    if h == "when": return "(when %s %s)" % (to_sexpr(n[1]), to_sexpr(n[2]))
    if h == "if":   return "(iff %s %s %s)" % (to_sexpr(n[1]), to_sexpr(n[2]),
                                                to_sexpr(n[3]))
    if h == "begin":
        return "(begin %s)" % " ".join(to_sexpr(c) for c in n[1]) \
               if n[1] else "(begin nop)"
    op = {"+": "add", "-": "sub", "*": "mul", "=": "eq", "<": "lt", ">": "gt",
          "<=": "le", ">=": "ge", "and": "band", "or": "bor", "not": "bnot"}[h]
    return "(%s %s)" % (op, " ".join(to_sexpr(c) for c in n[1:]))

def tokens(n):
    return to_sexpr(n).replace("(", " ( ").replace(")", " ) ").split()

def pretty(n, ind=0):
    pad = "  " * ind
    h = n[0]
    if h == "begin":
        if not n[1]:
            return pad + "(begin)"
        return pad + "(begin\n" + "\n".join(pretty(c, ind + 1)
               for c in n[1]) + ")"
    if h in ("if", "when"):
        head = "(%s %s" % (h, to_sexpr(n[1]))
        body = "\n".join(pretty(c, ind + 1) for c in n[2:])
        return pad + head + "\n" + body + ")"
    return pad + to_sexpr(n)

# ============================================================================
# 2. CPU interpreter (single program; used to verify the batched sim)
# ============================================================================
def _roll_np(t, ax, k):                 # zero-fill shift (matches GPU _roll)
    r = np.roll(t, k, ax)
    sl = [slice(None)] * 3
    sl[ax] = slice(0, k) if k > 0 else slice(k, None)
    r[tuple(sl)] = 0
    return r

def diffuse_np(src_val, src_mask):
    g = np.zeros_like(src_val)
    for _ in range(3):
        nb = np.zeros_like(g)
        for ax in (0, 1, 2):
            nb += _roll_np(g, ax, 1) + _roll_np(g, ax, -1)
        g = 0.5 * g + 0.5 * (nb / 6.0)
        g = np.where(src_mask, src_val, g)
    return g

def cpu_sim(prog, ticks=TICKS):
    cells = {(C, C, C): {"_seed": True}}
    grad = {g: np.zeros((G, G, G), np.float32) for g in GRADS}
    occ = np.zeros((G, G, G), bool); occ[C, C, C] = True
    snaps = []
    for _ in range(ticks):
        emit_v = {g: np.zeros((G, G, G), np.float32) for g in GRADS}
        emit_m = {g: np.zeros((G, G, G), bool) for g in GRADS}
        reps = []
        occupied = set(cells.keys())          # start-of-tick occupancy
        prev = {p: dict(s) for p, s in cells.items()}
        for pos, st in list(cells.items()):
            ctx = {"pos": pos, "st": st, "grad": grad, "emit_v": emit_v,
                   "emit_m": emit_m, "reps": reps, "occ": occupied}
            _ev_stmt(prog, ctx, True)
        for g in GRADS:
            grad[g] = diffuse_np(emit_v[g], emit_m[g]) * occ
        for pos, d, child in reps:
            np_ = (pos[0] + d[0], pos[1] + d[1], pos[2] + d[2])
            if all(0 <= np_[k] < G for k in range(3)) and np_ not in cells:
                cells[np_] = dict(child)      # child inherits parent state
                occ[np_] = True
        snaps.append(occ.copy())
        if cells == prev and not reps:
            break
    while len(snaps) < ticks:
        snaps.append(snaps[-1].copy())
    return snaps

def _ev_expr(n, ctx):
    h = n[0]; st = ctx["st"]
    if h == "c":
        return (1.0 if n[1] else 0.0) if isinstance(n[1], bool) else n[1]
    if h == "seed":  return 1.0 if st.get("_seed") else 0.0
    if h == "get":   return float(st.get(n[1], 0.0))
    if h == "read":
        p = ctx["pos"]; return float(ctx["grad"][n[1]][p])
    if h in ARITH:
        a, b = _ev_expr(n[1], ctx), _ev_expr(n[2], ctx)
        return a + b if h == "+" else a - b if h == "-" else a * b
    if h in CMP:
        a, b = _ev_expr(n[1], ctx), _ev_expr(n[2], ctx)
        return float({"=": a == b, "<": a < b, ">": a > b,
                      "<=": a <= b, ">=": a >= b}[h])
    if h == "and": return 1.0 if (_ev_expr(n[1], ctx) and _ev_expr(n[2], ctx)) else 0.0
    if h == "or":  return 1.0 if (_ev_expr(n[1], ctx) or _ev_expr(n[2], ctx)) else 0.0
    if h == "not": return 0.0 if _ev_expr(n[1], ctx) else 1.0
    if h == "nbr":
        p, o = ctx["pos"], DIR_OFF[n[1]]
        return 1.0 if (p[0] + o[0], p[1] + o[1], p[2] + o[2]) \
            in ctx["occ"] else 0.0
    return 0.0

def _ev_stmt(n, ctx, live):
    if not live:
        return
    h = n[0]
    if h == "begin":
        for c in n[1]:
            _ev_stmt(c, ctx, live)
    elif h == "if":
        c = _ev_expr(n[1], ctx) > 0.5
        _ev_stmt(n[2], ctx, c); _ev_stmt(n[3], ctx, not c)
    elif h == "when":
        _ev_stmt(n[2], ctx, _ev_expr(n[1], ctx) > 0.5)
    elif h == "set!":
        ctx["st"][n[1]] = _ev_expr(n[2], ctx)
    elif h == "emit":
        p = ctx["pos"]; v = _ev_expr(n[2], ctx)
        ctx["emit_v"][n[1]][p] = v; ctx["emit_m"][n[1]][p] = True
    elif h == "rep":
        child = {k: v for k, v in ctx["st"].items() if k != "_seed"}
        ctx["reps"].append((ctx["pos"], DIR_OFF[n[1]], child))

# ============================================================================
# 3. Batched GPU tensor simulator  (the hot path)
# ============================================================================
NS = len(SLOTS)
def _roll(t, off):
    """Shift spatial dims by off=(dx,dy,dz), zero-fill (no wrap)."""
    dx, dy, dz = off
    t = torch.roll(t, (dx, dy, dz), dims=(-3, -2, -1))
    if dx > 0:  t[..., :dx, :, :] = 0
    elif dx < 0: t[..., dx:, :, :] = 0
    if dy > 0:  t[..., :, :dy, :] = 0
    elif dy < 0: t[..., :, dy:, :] = 0
    if dz > 0:  t[..., :, :, :dz] = 0
    elif dz < 0: t[..., :, :, dz:] = 0
    return t

class World:
    """Batched world.  B candidates evaluated in parallel as the batch dim."""
    def __init__(self, B):
        self.B = B
        z = lambda *s: torch.zeros((B, *s), device=DEV)
        self.occ  = torch.zeros((B, G, G, G), dtype=torch.bool, device=DEV)
        self.occ[:, C, C, C] = True
        self.seed = self.occ.clone()                       # persistent is-seed
        self.st   = z(NS, G, G, G)                          # per-slot float
        self.grad = z(4, G, G, G)                           # prev-tick fields

    def diffuse(self, ev, em):
        g = torch.zeros_like(ev)
        for _ in range(3):
            nb = (_roll(g, (1, 0, 0)) + _roll(g, (-1, 0, 0)) +
                  _roll(g, (0, 1, 0)) + _roll(g, (0, -1, 0)) +
                  _roll(g, (0, 0, 1)) + _roll(g, (0, 0, -1)))
            g = 0.5 * g + 0.5 * (nb / 6.0)
            g = torch.where(em, ev, g)
        return g

def ev_expr(n, W):
    h = n[0]
    if h == "c":
        return torch.full((W.B, G, G, G),
                          (1.0 if n[1] else 0.0) if isinstance(n[1], bool)
                          else float(n[1]), device=DEV)
    if h == "seed": return W.seed.float()
    if h == "get":  return W.st[:, SLOT_IX[n[1]]]
    if h == "read": return W.grad[:, GRAD_IX[n[1]]]
    if h == "nbr":  # occupancy of the cell one step in dir n[1]
        o = DIR_OFF[n[1]]
        return _roll(W.occ, (-o[0], -o[1], -o[2]))
    if h in ARITH:
        a, b = ev_expr(n[1], W), ev_expr(n[2], W)
        r = a + b if h == "+" else a - b if h == "-" else a * b
        return torch.clamp(r, -1e4, 1e4)
    if h in CMP:
        a, b = ev_expr(n[1], W), ev_expr(n[2], W)
        r = {"=": torch.isclose(a, b, atol=1e-6), "<": a < b, ">": a > b,
             "<=": a <= b, ">=": a >= b}[h]
        return r.float()
    if h == "and": return (ev_expr(n[1], W) > .5) & (ev_expr(n[2], W) > .5)
    if h == "or":  return ((ev_expr(n[1], W) > .5) | (ev_expr(n[2], W) > .5)).float()
    if h == "not": return (ev_expr(n[1], W) <= .5).float()
    return torch.zeros((W.B, G, G, G), device=DEV)

def _mask(x):
    return x if x.dtype == torch.bool else (x > .5)

def ev_stmt(n, W, live, acc):
    """live: bool [B,G,G,G] cells executing this stmt.  acc collects effects."""
    h = n[0]
    if h == "begin":
        for c in n[1]:
            ev_stmt(c, W, live, acc)
    elif h == "if":
        c = _mask(ev_expr(n[1], W))
        ev_stmt(n[2], W, live & c, acc)
        ev_stmt(n[3], W, live & (~c), acc)
    elif h == "when":
        ev_stmt(n[2], W, live & _mask(ev_expr(n[1], W)), acc)
    elif h == "set!":
        ix = SLOT_IX[n[1]]
        val = ev_expr(n[2], W)
        if SLOT_TY[n[1]] == "b":
            val = (_mask(val)).float()
        W.st[:, ix] = torch.where(live, val, W.st[:, ix])
    elif h == "emit":
        gi = GRAD_IX[n[1]]
        v = ev_expr(n[2], W)
        acc["ev"][:, gi] = torch.where(live, v, acc["ev"][:, gi])
        acc["em"][:, gi] |= live
    elif h == "rep":
        acc["rep"][n[1]] |= live
        # snapshot parent state AT THE rep CALL (morpheus semantics): later
        # set!s in the same tick must not leak into the child.
        acc["repst"][n[1]] = torch.where(live.unsqueeze(1), W.st,
                                         acc["repst"][n[1]])

@torch.no_grad()
def simulate(progs, targets_t, target_edt, diag, ticks=TICKS,
             record_best=True, record_traj=False):
    """progs: list length B.  targets_t/target_edt: [B,G,G,G].  Returns
    (best_score[B], best_occ[B,G,G,G] bool, traj or None)."""
    B = len(progs)
    W = World(B)
    best = torch.full((B,), -1e9, device=DEV)
    best_occ = W.occ.clone()
    traj = [] if record_traj else None
    for tk in range(ticks):
        acc = {"ev": torch.zeros((B, 4, G, G, G), device=DEV),
               "em": torch.zeros((B, 4, G, G, G), dtype=torch.bool, device=DEV),
               "rep": {d: torch.zeros((B, G, G, G), dtype=torch.bool,
                                      device=DEV) for d in DIRS},
               "repst": {d: torch.zeros((B, NS, G, G, G), device=DEV)
                         for d in DIRS}}
        # Each program runs only on its own batch slice (views, written
        # through to W) so total tensor work is O(B), not O(B^2).
        for i, p in enumerate(progs):
            Wi = type("SW", (), {})()
            Wi.B = 1
            Wi.occ = W.occ[i:i + 1]; Wi.seed = W.seed[i:i + 1]
            Wi.st = W.st[i:i + 1]; Wi.grad = W.grad[i:i + 1]
            acci = {"ev": acc["ev"][i:i + 1], "em": acc["em"][i:i + 1],
                    "rep": {d: acc["rep"][d][i:i + 1] for d in DIRS},
                    "repst": {d: acc["repst"][d][i:i + 1] for d in DIRS}}
            ev_stmt(p, Wi, Wi.occ.clone(), acci)
        # zero state/grad on empty cells (locality: dead voxels hold nothing)
        W.st *= W.occ.unsqueeze(1)
        W.grad = W.diffuse(acc["ev"], acc["em"]) * W.occ.unsqueeze(1)
        grew = torch.zeros(B, dtype=torch.bool, device=DEV)
        filled = torch.zeros_like(W.occ)
        for d, req in acc["rep"].items():
            off = DIR_OFF[d]
            new = _roll(req, off) & (~W.occ) & (~filled)
            # child inherits the parent's state as snapshot at the rep call
            child = _roll(acc["repst"][d], off)
            nm = new.unsqueeze(1)
            W.st = torch.where(nm, child, W.st)
            W.occ |= new
            filled |= new
            grew |= new.any(dim=(1, 2, 3))
        # best-tick fitness
        g = W.occ.float()
        inter = torch.minimum(g, targets_t).sum((1, 2, 3))
        union = torch.maximum(g, targets_t).sum((1, 2, 3)) + 1e-6
        iou = inter / union
        cham = (g * target_edt).sum((1, 2, 3)) / (g.sum((1, 2, 3)) + 1e-6) / diag
        score = iou - 0.1 * cham
        imp = score > best
        best = torch.where(imp, score, best)
        best_occ = torch.where(imp.view(B, 1, 1, 1), W.occ, best_occ)
        if record_traj and tk % 6 == 0:
            traj.append(W.occ[0].clone().cpu().numpy())
    return best.cpu().numpy(), best_occ.cpu().numpy(), traj

# ============================================================================
# 4. Target shapes — 12 hardcoded centered 32^3 bool arrays
# ============================================================================
def _z():
    return np.zeros((G, G, G), bool)

def make_targets():
    T = {}
    a = _z(); a[C, C, C] = True; T["single_cell"] = a
    a = _z(); a[C, C, C - 2:C + 3] = True; T["line_z_5"] = a
    a = _z(); a[C - 2:C + 3, C, C] = True; T["line_x_5"] = a
    a = _z(); a[C - 1:C + 2, C - 1:C + 2, C] = True; T["plane_xy_3"] = a
    a = _z(); a[C - 1:C + 2, C - 1:C + 2, C - 1:C + 2] = True; T["cube_3"] = a
    a = _z(); a[C, C, C - 5:C + 5] = True; T["rod_z_10"] = a
    a = _z()
    a[C - 3:C + 4, C, C] = True; a[C, C - 3:C + 4, C] = True
    a[C, C, C - 3:C + 4] = True; T["cross_3d"] = a
    a = _z()
    for x in range(G):
        for y in range(G):
            r = math.hypot(x - C, y - C)
            if 3.5 <= r <= 4.5:
                a[x, y, C] = True
    T["ring_xy"] = a
    a = _z()
    for x in range(G):
        for y in range(G):
            if (x - C) ** 2 + (y - C) ** 2 <= 4:
                a[x, y, C - 5:C + 5] = True
    T["cylinder_r2_h10"] = a
    a = _z()
    a[C - 2:C + 3, C - 2:C + 3, C - 2:C + 3] = True
    a[C - 1:C + 2, C - 1:C + 2, C - 1:C + 2] = False
    T["hollow_cube_5"] = a
    a = _z()
    for k in range(8):
        rr = 4 - int(4 * k / 8)
        for x in range(G):
            for y in range(G):
                if (x - C) ** 2 + (y - C) ** 2 <= rr * rr:
                    a[x, y, C - 4 + k] = True
    T["cone_h8"] = a
    a = _z()
    for k in range(12):
        ang = k * 0.9
        x = int(round(C + 3 * math.cos(ang)))
        y = int(round(C + 3 * math.sin(ang)))
        a[x, y, C - 6 + k] = True
    T["helix_h12"] = a
    return T

TARGETS = make_targets()
TNAMES = list(TARGETS)            # 12 names, drives the 4x3 card grid

def edt(mask):
    """Exact squared-Euclidean distance to nearest True voxel (separable)."""
    INF = 1e9
    f = np.where(mask, 0.0, INF).astype(np.float64)
    n = G
    idx = np.arange(n)
    cost = (idx[:, None] - idx[None, :]) ** 2     # [n,n]
    for ax in (0, 1, 2):
        f = np.moveaxis(f, ax, -1)
        sh = f.shape
        fl = f.reshape(-1, n)
        fl = (fl[:, None, :] + cost[None, :, :]).min(axis=2)
        f = fl.reshape(sh)
        f = np.moveaxis(f, -1, ax)
    return np.sqrt(f).astype(np.float32)

TARGET_T   = {k: torch.tensor(v.astype(np.float32), device=DEV)
              for k, v in TARGETS.items()}
TARGET_EDT = {k: torch.tensor(edt(v), device=DEV) for k, v in TARGETS.items()}
DIAG = math.sqrt(3) * G

# ============================================================================
# 5. Hand-written templates — minimum coordination idioms (closed DSL)
# ============================================================================
def TPL_do_nothing():
    return ("begin", [])

def TPL_seed_rep_pz():
    # seed marks itself, every cell pushes +z -> grows a rising line
    return ("begin", [("rep", "+z")])

def TPL_seed_emit_read():
    # seed sources g0; cells near the source thicken laterally
    return ("begin", [
        ("when", ("seed",), ("emit", "g0", ("c", 1.0))),
        ("when", (">", ("read", "g0"), ("c", 0.0)),
            ("begin", [("rep", "+x"), ("rep", "-x")]))])

def TPL_rod_marker():
    # latch b0 on first tick, keep extending +z; emit g1 so it stays solid
    return ("begin", [
        ("set!", "b0", ("c", True)),
        ("when", ("get", "b0"), ("rep", "+z")),
        ("emit", "g1", ("c", 1.0))])

def TPL_axis_plus_lateral():
    # close-to-cylinder: axis climbs +z, sources g0; cells in the g0
    # isosurface grow laterally -> a thick column
    return ("begin", [
        ("when", ("seed",), ("set!", "b1", ("c", True))),
        ("rep", "+z"),
        ("emit", "g0", ("c", 1.0)),
        ("when", (">", ("read", "g0"), ("c", 0.15)),
            ("begin", [("rep", "+x"), ("rep", "-x"),
                       ("rep", "+y"), ("rep", "-y")]))])

def TPL_line_z():       # centered z growth -> line_z_5, rod_z_10
    return ("begin", [("rep", "+z"), ("rep", "-z")])

def TPL_line_x():       # centered x growth -> line_x_5, cross arm
    return ("begin", [("rep", "+x"), ("rep", "-x")])

def TPL_plane_xy():     # centered planar fill -> plane_xy_3, ring
    return ("begin", [("rep", "+x"), ("rep", "-x"),
                      ("rep", "+y"), ("rep", "-y")])

def TPL_box():          # 6-way fill -> cube_3, hollow_cube, blobs
    return ("begin", [("rep", d) for d in DIRS])

def TPL_cross():        # axis-aligned arms -> cross_3d
    return ("begin", [("when", ("seed",),
            ("begin", [("rep", d) for d in DIRS])),
            ("rep", "+z"), ("rep", "-z")])

def TPL_grad_ball():    # seed sources g0; bounded 6-way growth -> cube_3
    return ("begin", [
        ("emit", "g0", ("c", 1.0)),
        ("when", (">", ("read", "g0"), ("c", 0.30)),
            ("begin", [("rep", d) for d in DIRS]))])

def TPL_grad_disk():    # bounded planar growth -> plane_xy_3 / ring
    return ("begin", [
        ("emit", "g0", ("c", 1.0)),
        ("when", (">", ("read", "g0"), ("c", 0.30)),
            ("begin", [("rep", "+x"), ("rep", "-x"),
                       ("rep", "+y"), ("rep", "-y")]))])

def TPL_grad_cyl():     # seed bounds height (g1), column bounds radius (g0)
    return ("begin", [
        ("when", ("seed",), ("emit", "g1", ("c", 1.0))),
        ("when", (">", ("read", "g1"), ("c", 0.30)),
            ("begin", [("rep", "+z"), ("rep", "-z")])),
        ("emit", "g0", ("c", 1.0)),
        ("when", (">", ("read", "g0"), ("c", 0.40)),
            ("begin", [("rep", "+x"), ("rep", "-x"),
                       ("rep", "+y"), ("rep", "-y")]))])

# --- morpheus-style decaying-potential idioms (need nbr + state inherit) ---
def _decay(dirs, slot="f0", dec=0.78, stop=0.3):
    # frontier-only growth gated by an inherited potential that decays each
    # tick; child inherits the parent's full state (incl. the potential).
    body = [("when", ("seed",), ("set!", slot, ("c", 1.0)))]
    for d in dirs:
        body.append(("when", ("and", (">", ("get", slot), ("c", stop)),
                              ("not", ("nbr", d))), ("rep", d)))
    body.append(("set!", slot, ("*", ("get", slot), ("c", dec))))
    return ("begin", body)

def TPL_decay_rod():    # centered bounded rod -> line_z_5 / rod_z_10
    return _decay(["+z", "-z"], "f0", 0.80, 0.30)

def TPL_decay_plane():  # centered bounded disk -> plane_xy_3 / ring
    return _decay(["+x", "-x", "+y", "-y"], "f0", 0.70, 0.30)

def TPL_decay_box():    # centered bounded blob -> cube_3 / hollow_cube
    return _decay(DIRS, "f0", 0.70, 0.30)

def TPL_decay_cyl():    # axis decays in z; every cell decays radially in xy
    return ("begin", [
        ("when", ("seed",), ("begin", [("set!", "f0", ("c", 1.0)),
                                        ("set!", "f1", ("c", 1.0))])),
        ("when", ("and", (">", ("get", "f0"), ("c", 0.30)),
                  ("not", ("nbr", "+z"))), ("rep", "+z")),
        ("when", ("and", (">", ("get", "f0"), ("c", 0.30)),
                  ("not", ("nbr", "-z"))), ("rep", "-z")),
        ("set!", "f0", ("*", ("get", "f0"), ("c", 0.85))),
        ("when", (">", ("get", "f1"), ("c", 0.40)),
            ("begin", [("when", ("not", ("nbr", "+x")), ("rep", "+x")),
                       ("when", ("not", ("nbr", "-x")), ("rep", "-x")),
                       ("when", ("not", ("nbr", "+y")), ("rep", "+y")),
                       ("when", ("not", ("nbr", "-y")), ("rep", "-y"))])),
        ("set!", "f1", ("*", ("get", "f1"), ("c", 0.55)))])

TEMPLATES = [TPL_do_nothing, TPL_seed_rep_pz, TPL_seed_emit_read,
             TPL_rod_marker, TPL_axis_plus_lateral, TPL_line_z, TPL_line_x,
             TPL_plane_xy, TPL_box, TPL_cross, TPL_grad_ball, TPL_grad_disk,
             TPL_grad_cyl, TPL_decay_rod, TPL_decay_plane, TPL_decay_box,
             TPL_decay_cyl]

# templates biased per target family so each card starts from a sane idiom
TPL_HINT = {
    "single_cell": [TPL_do_nothing], "line_z_5": [TPL_decay_rod, TPL_line_z],
    "line_x_5": [TPL_line_x],
    "plane_xy_3": [TPL_decay_plane, TPL_grad_disk],
    "cube_3": [TPL_decay_box, TPL_grad_ball],
    "rod_z_10": [TPL_decay_rod, TPL_line_z],
    "cross_3d": [TPL_cross], "ring_xy": [TPL_decay_plane, TPL_grad_disk],
    "cylinder_r2_h10": [TPL_decay_cyl, TPL_grad_cyl],
    "hollow_cube_5": [TPL_decay_box, TPL_grad_ball],
    "cone_h8": [TPL_decay_cyl, TPL_grad_cyl],
    "helix_h12": [TPL_axis_plus_lateral, TPL_decay_rod]}

# ============================================================================
# 6. Structural mutation
# ============================================================================
def _replace(root, target, repl):
    if root is target:
        return repl
    if root[0] == "begin":
        return ("begin", [_replace(c, target, repl) for c in root[1]])
    if not isinstance(root, tuple):
        return root
    return tuple([root[0]] + [_replace(c, target, repl)
                              if isinstance(c, tuple) else c
                              for c in root[1:]])


# ---- type system: structural validate + HM-ish typecheck, used by
# ---- mutation/recognition so we never simulate ill-typed trees ----
def validate(n):
    """Structural check: symbol positions hold valid atoms, no holes left."""
    if not isinstance(n, tuple):
        raise TypeError
    h = n[0]
    if h == "#":
        raise TypeError
    if h == "get" and n[1] not in SLOT_IX: raise TypeError
    if h == "read" and n[1] not in GRAD_IX: raise TypeError
    if h == "nbr" and n[1] not in DIR_OFF: raise TypeError
    if h == "rep" and n[1] not in DIR_OFF: raise TypeError
    if h == "set!" and n[1] not in SLOT_IX: raise TypeError
    if h == "emit" and n[1] not in GRAD_IX: raise TypeError
    if h == "begin":
        for c in n[1]:
            validate(c)
    else:
        for c in n[1:]:
            if isinstance(c, tuple):
                validate(c)

def typecheck(n):
    """Raise on ill-typed trees so we never simulate garbage."""
    h = n[0]
    if h in ("c", "seed", "get", "read", "rep", "nbr"):
        return
    if h in ARITH:
        for c in n[1:]:
            if ty_of(c) != "f":
                raise TypeError
            typecheck(c)
    elif h in CMP:
        for c in n[1:]:
            if ty_of(c) != "f":
                raise TypeError
            typecheck(c)
    elif h in ("and", "or", "not"):
        for c in n[1:]:
            if ty_of(c) != "b":
                raise TypeError
            typecheck(c)
    elif h == "set!":
        if ty_of(n[2]) != SLOT_TY[n[1]]:
            raise TypeError
        typecheck(n[2])
    elif h == "emit":
        if ty_of(n[2]) != "f":
            raise TypeError
        typecheck(n[2])
    elif h == "when":
        if ty_of(n[1]) != "b":
            raise TypeError
        typecheck(n[1]); typecheck(n[2])
    elif h == "if":
        if ty_of(n[1]) != "b":
            raise TypeError
        for c in n[1:]:
            typecheck(c)
    elif h == "begin":
        for c in n[1]:
            typecheck(c)

def instantiate_abstraction(ab):
    """Fill an abstraction's holes with fresh typed exprs."""
    body, ar = ab["body"], ab["arity"]
    fills = {}
    def walk(n):
        if isinstance(n, tuple) and n and n[0] == "#":
            i = n[1]
            if i not in fills:
                fills[i] = gen_expr(random.choice(["f", "b"]), 2)
            return fills[i]
        if isinstance(n, tuple):
            if n[0] == "begin":
                return ("begin", [walk(c) for c in n[1]])
            return tuple([n[0]] + [walk(c) if isinstance(c, tuple) else c
                                   for c in n[1:]])
        return n
    try:
        inst = walk(body)
        validate(inst)
        typecheck(inst)
        return inst
    except Exception:
        return None

def mutate(prog, lib):
    p = prog
    op = random.choice(["prim", "wrap", "del", "slot", "cmp", "lib", "graft"])
    nodes = list(subnodes(p))
    try:
        if op == "prim":
            cands = [(n, t) for n, t in nodes if t in ("f", "b")]
            n, t = random.choice(cands)
            return _replace(p, n, gen_expr(t, 3))
        if op == "wrap":
            cands = [n for n, t in nodes if t == "s" and n is not p]
            n = random.choice(cands)
            return _replace(p, n, ("when", gen_expr("b", 3), n))
        if op == "del":
            cands = [n for n, t in nodes if t == "s" and n[0] != "begin"
                     and n is not p]
            n = random.choice(cands)
            return _replace(p, n, ("begin", []))
        if op == "slot":
            cands = [n for n, t in nodes if n[0] == "get"]
            n = random.choice(cands)
            same = [s for s in SLOTS if SLOT_TY[s] == SLOT_TY[n[1]]]
            return _replace(p, n, ("get", random.choice(same)))
        if op == "cmp":
            cands = [n for n, t in nodes if n[0] in CMP or n[0] in ARITH]
            n = random.choice(cands)
            pool = CMP if n[0] in CMP else ARITH
            return _replace(p, n, tuple([random.choice(pool)] + list(n[1:])))
        if op == "lib" and lib:
            ab = random.choice(lib)
            sub = instantiate_abstraction(ab)
            if sub is not None:
                cands = [n for n, t in nodes if t == ty_of(sub) and n is not p]
                if cands:
                    return _replace(p, random.choice(cands), sub)
        if op == "graft":
            cands = [n for n, t in nodes if t == "s" and n is not p]
            n = random.choice(cands)
            return _replace(p, n, ("begin", [n, gen_stmt(3)]))
    except (IndexError, ValueError):
        pass
    return ("begin", p[1] + [gen_stmt(3)]) if p[0] == "begin" else p

# ============================================================================

# ---- self-test (manual / headless only; NOT on the UI path) ----------------
def gpu_final(p, ticks):
    """Run one program through the exact simulate() tick body, return
    final occupancy (for CPU-equivalence checks)."""
    W = World(1)
    for tk in range(ticks):
        acc = {"ev": torch.zeros((1, 4, G, G, G), device=DEV),
               "em": torch.zeros((1, 4, G, G, G), dtype=torch.bool,
                                 device=DEV),
               "rep": {d: torch.zeros((1, G, G, G), dtype=torch.bool,
                                      device=DEV) for d in DIRS},
               "repst": {d: torch.zeros((1, NS, G, G, G), device=DEV)
                         for d in DIRS}}
        ev_stmt(p, W, W.occ.clone(), acc)
        W.st *= W.occ.unsqueeze(1)
        W.grad = W.diffuse(acc["ev"], acc["em"]) * W.occ.unsqueeze(1)
        filled = torch.zeros_like(W.occ)
        for d, req in acc["rep"].items():
            off = DIR_OFF[d]
            new = _roll(req, off) & (~W.occ) & (~filled)
            child = _roll(acc["repst"][d], off)
            W.st = torch.where(new.unsqueeze(1), child, W.st)
            W.occ |= new
            filled |= new
    return W.occ[0].cpu().numpy()

def self_test(ticks=8):
    # quick CPU/GPU equivalence — the slow part is the Python cpu_sim, so
    # keep it short and log each template so the console never goes silent.
    for tpl in (TPL_seed_rep_pz, TPL_decay_rod, TPL_decay_cyl):
        p = tpl()
        cpu = cpu_sim(p, ticks=ticks)[-1]
        gpu = gpu_final(p, ticks)
        ok = (gpu == cpu).mean()
        assert ok > 0.999, "sim mismatch %.4f on %s" % (ok, tpl.__name__)
        log("  self-test %-22s CPU==GPU ok" % tpl.__name__)
    log("self-test ok: batched sim matches CPU interpreter")

# ============================================================================
