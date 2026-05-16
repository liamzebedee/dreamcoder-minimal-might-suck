# mc_learn.py — recognition model, Stitch library learning, thread-safe
# State, checkpoint persistence, wake-sleep training loop + heartbeat.

from mc_sim import *

# 7. Recognition model — Linear encoder + tiny transformer decoder
# ============================================================================
VOCAB = ["<pad>", "<bos>", "<eos>", "(", ")", "nop", "z", "one", "neg",
         "true", "false", "is-seed", "get", "read", "nbr", "rep", "set",
         "emit",
         "when", "iff", "begin", "add", "sub", "mul", "eq", "lt", "gt",
         "le", "ge", "band", "bor", "bnot"] + SLOTS + GRADS + \
        ["px", "nx", "py", "ny", "pz", "nz"]
V2I = {t: i for i, t in enumerate(VOCAB)}
NV  = len(VOCAB)

class Recog(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.enc = nn.Linear(G ** 3, 256)
        self.proj = nn.Linear(256, d)
        self.emb = nn.Embedding(NV, d)
        self.pos = nn.Parameter(torch.randn(80, d) * .02)
        layer = nn.TransformerDecoderLayer(d, 4, 2 * d, batch_first=True)
        self.dec = nn.TransformerDecoder(layer, 2)
        self.out = nn.Linear(d, NV)

    def forward(self, vox, toks):
        mem = self.proj(torch.relu(self.enc(vox))).unsqueeze(1)
        y = self.emb(toks) + self.pos[:toks.size(1)]
        m = nn.Transformer.generate_square_subsequent_mask(
            toks.size(1)).to(toks.device)
        return self.out(self.dec(y, mem, tgt_mask=m))

RM = Recog().to(DEV)
OPT = torch.optim.AdamW(RM.parameters(), lr=3e-4)

def tok_ids(prog, maxlen=70):
    s = ["<bos>"] + tokens(prog) + ["<eos>"]
    s = s[:maxlen]
    return [V2I.get(t, V2I["nop"]) for t in s]

def train_recog(data, epochs=1):
    if not data:
        return
    RM.train()
    random.shuffle(data)
    for _ in range(epochs):
        for i in range(0, len(data), 32):
            batch = data[i:i + 32]
            vox = torch.tensor(np.stack([v.reshape(-1).astype(np.float32)
                                         for v, _ in batch]), device=DEV)
            seqs = [tok_ids(p) for _, p in batch]
            m = max(len(s) for s in seqs)
            T = torch.tensor([s + [0] * (m - len(s)) for s in seqs],
                             device=DEV)
            logits = RM(vox, T[:, :-1])
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, NV), T[:, 1:].reshape(-1), ignore_index=0)
            OPT.zero_grad(); loss.backward(); OPT.step()

@torch.no_grad()
def recog_sample(target_vox, k):
    """Sample k token sequences from the model; parse the typed ones."""
    if not USE_RECOG:
        return []
    RM.eval()
    vox = torch.tensor(target_vox.reshape(1, -1).astype(np.float32),
                       device=DEV).expand(k, -1)
    seq = torch.full((k, 1), V2I["<bos>"], device=DEV, dtype=torch.long)
    for _ in range(60):
        logits = RM(vox, seq)[:, -1]
        nxt = torch.multinomial(torch.softmax(logits / 1.0, -1), 1)
        seq = torch.cat([seq, nxt], 1)
    out = []
    for row in seq.cpu().numpy():
        toks = [VOCAB[i] for i in row[1:]]
        p = parse_sexpr(toks)
        if p is not None:
            out.append(p)
    return out

# ---- s-expr parser back into typed AST (best-effort; reject ill-typed) -----
_REV = {"add": "+", "sub": "-", "mul": "*", "eq": "=", "lt": "<", "gt": ">",
        "le": "<=", "ge": ">=", "band": "and", "bor": "or", "bnot": "not"}
_RDIR = {"px": "+x", "nx": "-x", "py": "+y", "ny": "-y", "pz": "+z",
         "nz": "-z"}

def parse_sexpr(toks):
    pos = [0]
    def rd():
        if pos[0] >= len(toks):
            raise ValueError
        t = toks[pos[0]]; pos[0] += 1
        if t == "<eos>":
            raise ValueError
        if t == "(":
            head = toks[pos[0]]; pos[0] += 1
            args = []
            while pos[0] < len(toks) and toks[pos[0]] != ")":
                args.append(rd())
            if pos[0] < len(toks):
                pos[0] += 1
            return mk(head, args)
        return mk(t, None)
    def mk(h, args):
        if args is None:
            if h == "z":   return ("c", 0.0)
            if h == "one": return ("c", 1.0)
            if h == "neg": return ("c", -1.0)
            if h == "true": return ("c", True)
            if h == "false": return ("c", False)
            if h == "is-seed": return ("seed",)
            raise ValueError
        if h == "get" and args == [] or h == "get":
            return ("get", args[0]) if args and args[0] in SLOT_IX else \
                   ("get", "f0")
        if h == "read":
            return ("read", args[0] if args and args[0] in GRAD_IX else "g0")
        if h == "nbr":
            return ("nbr", _RDIR.get(args[0] if args else "pz", "+z"))
        if h == "rep":
            return ("rep", _RDIR.get(args[0] if args else "pz", "+z"))
        if h == "set":
            s = args[0] if args and args[0] in SLOT_IX else "f0"
            return ("set!", s, args[1] if len(args) > 1 else ("c", 1.0))
        if h == "emit":
            g = args[0] if args and args[0] in GRAD_IX else "g0"
            return ("emit", g, args[1] if len(args) > 1 else ("c", 1.0))
        if h == "when":
            return ("when", args[0], args[1]) if len(args) >= 2 else \
                   ("begin", [])
        if h == "iff":
            return ("if", args[0], args[1], args[2]) if len(args) >= 3 else \
                   ("begin", [])
        if h == "begin":
            return ("begin", [a for a in args
                              if isinstance(a, tuple) and a[0] != "c"])
        if h in _REV:
            o = _REV[h]
            if o == "not":
                return ("not", args[0])
            return (o, args[0], args[1]) if len(args) >= 2 else ("c", 0.0)
        raise ValueError
    try:
        p = rd()
        if p[0] != "begin":
            p = ("begin", [p]) if ty_of(p) == "s" else ("begin", [])
        validate(p); typecheck(p)
        return p
    except (ValueError, IndexError, KeyError, TypeError):
        return None

# ============================================================================
# 8. Library learning via Stitch
# ============================================================================
LIB = []   # list of {id, body(AST with ('#',i) holes), arity, sexpr, usage}

def parse_lib_body(toks):
    """Parse a stitch abstraction body; #0.. become ('#',i) holes."""
    pos = [0]
    def rd():
        t = toks[pos[0]]; pos[0] += 1
        if t == "(":
            head = toks[pos[0]]; pos[0] += 1
            args = []
            while toks[pos[0]] != ")":
                args.append(rd())
            pos[0] += 1
            from_mk = _lib_mk(head, args)
            return from_mk
        if t.startswith("#"):
            return ("#", int(t[1:]))
        return _lib_mk(t, None)
    try:
        return rd()
    except Exception:
        return None

def _lib_mk(h, args):
    if args is None:
        return {"z": ("c", 0.0), "one": ("c", 1.0), "neg": ("c", -1.0),
                "true": ("c", True), "false": ("c", False),
                "is-seed": ("seed",)}.get(h, ("c", 0.0))
    if h in _REV:
        o = _REV[h]
        return ("not", args[0]) if o == "not" else (o, args[0], args[1])
    if h == "get":  return ("get", args[0])
    if h == "read": return ("read", args[0])
    if h == "nbr":  return ("nbr", _RDIR.get(args[0], "+z"))
    if h == "rep":  return ("rep", _RDIR.get(args[0], "+z"))
    if h == "set":  return ("set!", args[0], args[1])
    if h == "emit": return ("emit", args[0], args[1])
    if h == "when": return ("when", args[0], args[1])
    if h == "iff":  return ("if", args[0], args[1], args[2])
    if h == "begin": return ("begin", list(args))
    return ("c", 0.0)

def update_library(wake_progs):
    """Sleep: Abstraction (DreamCoder Eq.1, Fig.2 left).  Compress the best
    program found for EVERY task during waking (the replay set rho_x), not
    only perfectly-solved ones — Stitch's compression objective plays the
    role of  argmax_L P[L] prod_x max_rho P[x|rho]P[rho|L].  Opaque fn_N
    ids are kept (vanilla DreamCoder; naming is LILO's AutoDoc, not here)."""
    if not USE_STITCH:
        return
    # replay set: non-trivial wake solutions, de-duplicated
    seen, progs = set(), []
    for p in wake_progs:
        if size(p) < 3:                  # do-nothing / single-node: no structure
            continue
        s = to_sexpr(p)
        if s not in seen:
            seen.add(s); progs.append(s)
    if len(progs) < 2:
        return
    try:
        from stitch_core import compress
        res = compress(progs[:200], iterations=5, max_arity=3)
    except Exception:
        return
    LIB.clear()
    for ab in res.abstractions[:12]:
        bt = ab.body.replace("(", " ( ").replace(")", " ) ").split()
        body = parse_lib_body(bt)
        if body is None:
            continue
        # usage = times the abstraction appears across rewritten programs
        used = sum(r.replace("(", " ").replace(")", " ").split().count(ab.name)
                   for r in res.rewritten)
        LIB.append({"id": ab.name, "body": body, "arity": ab.arity,
                    "sexpr": ab.body, "usage": used})

# ============================================================================
# 9. Thread-safe State (renderer reads, trainer writes)
# ============================================================================
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.iter = 0
        self.phase = "idle"
        self.t0 = time.time()
        self.targets = []          # per-target dicts
        for nm in TNAMES:
            tv = TARGETS[nm]
            self.targets.append({
                "name": nm,
                "target_vox": np.argwhere(tv).astype(np.float32),
                "best_vox": np.zeros((0, 3), np.float32),
                "best_fit": 0.0, "prev_fit": 0.0, "fit_hist": [],
                "improved": False, "best_prog": ("begin", [])})
        self.library = []
        self.fitness_curve = []
        self.dreams = []                       # recent dreamed programs
        self.selected = 0                      # card the user is inspecting
        # controls (UI toggles, trainer obeys)
        self.run_train = threading.Event(); self.run_train.set()
        self.run_orbit = threading.Event(); self.run_orbit.set()
        self.stop = threading.Event()

    def gate(self):
        """Block here while training is paused; True if asked to stop."""
        while not self.run_train.is_set() and not self.stop.is_set():
            time.sleep(0.05)
        return self.stop.is_set()

    def snapshot(self):
        with self.lock:
            return dict(
                iter=self.iter, phase=self.phase,
                el=time.time() - self.t0, sel=self.selected,
                training=self.run_train.is_set(),
                orbit=self.run_orbit.is_set(),
                targets=[dict(name=t["name"], target_vox=t["target_vox"],
                              best_vox=t["best_vox"], best_fit=t["best_fit"],
                              improved=t["improved"],
                              best_prog=t["best_prog"]) for t in self.targets],
                library=list(self.library), curve=list(self.fitness_curve),
                dreams=list(self.dreams))

STATE = State()

# ---- persistence: resume training + dump learnt code to ./temp -------------
TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
CKPT = os.path.join(TEMP, "checkpoint.pkl")

def save_checkpoint(gbest, solns, it):
    try:
        os.makedirs(TEMP, exist_ok=True)
        with STATE.lock:
            tg = [dict(name=t["name"], best_fit=t["best_fit"],
                       best_prog=t["best_prog"], best_vox=t["best_vox"],
                       fit_hist=list(t["fit_hist"])) for t in STATE.targets]
            blob = dict(iter=it, targets=tg, library=LIB,
                        curve=list(STATE.fitness_curve),
                        dreams=list(STATE.dreams),
                        gbest={k: (v[0], v[1]) for k, v in gbest.items()},
                        solns=solns)
        tmp = CKPT + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(blob, f)
        os.replace(tmp, CKPT)
    except Exception as e:
        print("checkpoint save failed:", e)

def load_checkpoint(quiet=False):
    if not os.path.exists(CKPT):
        return None
    try:
        with open(CKPT, "rb") as f:
            b = pickle.load(f)
        bn = {t["name"]: t for t in b["targets"]}
        with STATE.lock:
            for t in STATE.targets:
                s = bn.get(t["name"])
                if s:
                    t["best_fit"] = s["best_fit"]
                    t["best_prog"] = s["best_prog"]
                    t["best_vox"] = s["best_vox"]
                    t["fit_hist"] = s["fit_hist"]
            STATE.fitness_curve = b.get("curve", [])
            STATE.dreams = b.get("dreams", [])
        LIB.clear(); LIB.extend(b.get("library", []))
        with STATE.lock:
            STATE.library = [dict(id=e["id"], usage=e["usage"],
                                  sexpr=e["sexpr"]) for e in LIB]
        if not quiet:
            print("resumed from checkpoint @ iter %d" % (b["iter"] + 1),
                  flush=True)
        return b
    except Exception as e:
        print("checkpoint load failed:", e)
        return None

def dump_code():
    """Write the raw learnt programs as readable source under ./temp."""
    try:
        pd = os.path.join(TEMP, "programs")
        os.makedirs(pd, exist_ok=True)
        with STATE.lock:
            tg = [(t["name"], t["best_fit"], t["best_prog"])
                  for t in STATE.targets]
            dreams = list(STATE.dreams)
        lines = ["# morphocoder — best learnt cell-program per target\n"]
        for nm, fit, prog in tg:
            tag = "SOLVED" if fit > 0.95 else "best"
            hdr = ";; %s  (%s fit=%.3f)\n" % (nm, tag, fit)
            src = hdr + pretty(prog) + "\n"
            with open(os.path.join(pd, nm + ".scm"), "w") as f:
                f.write(src)
            lines.append(hdr + pretty(prog) + "\n")
        with open(os.path.join(TEMP, "best_programs.txt"), "w") as f:
            f.write("\n".join(lines))
        with open(os.path.join(TEMP, "dreams.txt"), "w") as f:
            for d in dreams:
                f.write("~%-14s iou %.2f %dvox  %s\n" % (
                    d["near"], d["iou"], d["nv"], pretty(d["prog"])))
        with open(os.path.join(TEMP, "library.txt"), "w") as f:
            for e in LIB:
                f.write("%s  used %dx\n  %s\n\n" % (
                    e["id"], e["usage"], e["sexpr"]))
    except Exception as e:
        print("dump_code failed:", e)

# ============================================================================
# 10. Wake-sleep training loop (runs in a background thread)
# ============================================================================
def occ_to_pts(occ):
    return np.argwhere(occ).astype(np.float32)

RECOG_TRAINED = False        # recog_sample is useless (and slow) until trained

def init_population(name):
    vox = TARGETS[name].astype(np.float32)
    hint = TPL_HINT.get(name, TEMPLATES)
    pop = [random.choice(hint)() for _ in range(P // 3)]
    pop += [random.choice(TEMPLATES)() for _ in range(P // 4)]
    if RECOG_TRAINED:                       # skip the 12x transformer decode
        pop += recog_sample(vox, P // 6)    # at fresh startup -> instant wake
    while len(pop) < P:
        pop.append(gen_program(4))
    return pop[:P]

def evaluate(pop, name):
    tt = TARGET_T[name].expand(len(pop), -1, -1, -1)
    te = TARGET_EDT[name].expand(len(pop), -1, -1, -1)
    return simulate(pop, tt, te, DIAG)

def moran(pop, fit):
    fmax = max(fit) if max(fit) > 1e-6 else 1.0
    nxt = list(pop)
    for i in range(len(pop)):
        if random.random() < fit[i] / fmax:
            j = random.randrange(len(pop))
            nxt[j] = mutate(pop[i], LIB)
    # elitism: the best genome always survives unmutated
    nxt[random.randrange(len(nxt))] = pop[int(np.argmax(fit))]
    return nxt

def _heartbeat():
    """One status line every second so the console is never silent."""
    while not STATE.stop.is_set():
        with STATE.lock:
            it, ph = STATE.iter, STATE.phase
            mean = (sum(t["best_fit"] for t in STATE.targets) /
                    len(STATE.targets))
            solved = sum(1 for t in STATE.targets if t["best_fit"] > 0.95)
        log("iter %d  %-11s  mean=%.3f  solved=%d/12  lib=%d" % (
            it + 1, ph, mean, solved, len(LIB)))
        time.sleep(1.0)

def train_loop():
    gbest = {nm: (-1e9, ("begin", []), None) for nm in TNAMES}  # persistent
    solns = {}
    start = 0
    ck = load_checkpoint()                   # before heartbeat: real mean
    if ck:                                   # resume instead of re-waiting
        for nm, (bf, bp) in ck.get("gbest", {}).items():
            gbest[nm] = (bf, bp, None)
        solns = ck.get("solns", {})
        start = ck["iter"] + 1
    with STATE.lock:
        STATE.iter = start; STATE.phase = "init"
    threading.Thread(target=_heartbeat, daemon=True).start()
    log("training started (resume @ iter %d)" % (start + 1))
    pops = {nm: init_population(nm) for nm in TNAMES}
    # Train by default, forever: keep running wake-sleep iterations live so
    # the UI is always actively learning (gbest persists -> monotonic).
    it = start - 1
    while not STATE.stop.is_set():
        it += 1
        if STATE.gate():
            break
        with STATE.lock:
            STATE.iter = it; STATE.phase = "wake"
        log("iter %d  WAKE  (evolving %d targets)" % (it + 1, len(TNAMES)))
        for nm in TNAMES:
            if STATE.gate():
                break
            pop = pops[nm]
            for _ in range(GENS):                     # generations
                fit, occ, _ = evaluate(pop, nm)
                k = int(np.argmax(fit))
                if fit[k] > gbest[nm][0]:
                    gbest[nm] = (float(fit[k]), pop[k], occ[k])
                pop = moran(pop, list(fit))
            pops[nm] = pop
            bf, bp, bo = gbest[nm]
            if bf > 0.95:
                solns[nm] = bp
            log("  iter %d  %-16s best=%.3f%s" % (
                it + 1, nm, bf, "  SOLVED" if bf > 0.95 else ""))
            t = next(x for x in STATE.targets if x["name"] == nm)
            with STATE.lock:
                t["improved"] = bf > t["best_fit"] + 1e-4
                t["best_fit"] = float(bf)
                if bo is not None:           # keep checkpoint vox otherwise
                    t["best_vox"] = occ_to_pts(bo)
                t["best_prog"] = bp
                t["fit_hist"].append(float(bf))
            mean = float(np.mean([x["best_fit"] for x in STATE.targets]))
            with STATE.lock:
                STATE.fitness_curve.append(mean)
            save_checkpoint(gbest, solns, it)
            dump_code()
        # SLEEP — abstraction
        with STATE.lock:
            STATE.phase = "abstraction"
        log("iter %d  SLEEP/abstraction  (compressing replay set)" % (it + 1))
        wake_progs = [gbest[nm][1] for nm in TNAMES]      # rho_x replay set
        update_library(wake_progs)
        with STATE.lock:
            STATE.library = [dict(id=e["id"], usage=e["usage"],
                                  sexpr=e["sexpr"]) for e in LIB]
        log("  library: %d abstractions  [%s]" % (
            len(LIB), " ".join(e["id"] for e in LIB)))
        # SLEEP — dream + recognition (replays rho_x + fantasies)
        with STATE.lock:
            STATE.phase = "dream"
        log("iter %d  SLEEP/dream  (sampling fantasies, training recog)"
            % (it + 1))
        data = [(TARGETS[nm], gbest[nm][1]) for nm in TNAMES
                if size(gbest[nm][1]) >= 2]
        if USE_DREAMS:
            tstack = np.stack([TARGETS[n].astype(np.float32) for n in TNAMES])
            for _ in range(40):
                p = gen_program(4)
                try:
                    _, bo, _ = simulate([p], TARGET_T["single_cell"][None],
                                        TARGET_EDT["single_cell"][None], DIAG,
                                        ticks=24)
                    grown = bo[0].astype(np.float32)
                    data.append((grown, p))
                    nv = int(grown.sum())
                    if nv:                       # what shape did it dream?
                        inr = np.minimum(grown, tstack).sum((1, 2, 3))
                        uni = np.maximum(grown, tstack).sum((1, 2, 3)) + 1e-6
                        iou = inr / uni
                        bi = int(np.argmax(iou))
                        with STATE.lock:
                            STATE.dreams.insert(0, dict(
                                src=" ".join(tokens(p))[:120], nv=nv,
                                near=TNAMES[bi], iou=float(iou[bi]),
                                prog=p))
                            STATE.dreams = STATE.dreams[:14]
                except Exception:
                    pass
        train_recog(data, epochs=1)
        global RECOG_TRAINED
        RECOG_TRAINED = True
        save_checkpoint(gbest, solns, it)
        dump_code()
        log("iter %d DONE  mean_best=%.3f  solved=%d  lib=%d  "
            "(checkpoint+code written to ./temp)" % (
                it + 1, np.mean([x["best_fit"] for x in STATE.targets]),
                len(solns), len(LIB)))
    with STATE.lock:
        STATE.phase = "idle"
    save_checkpoint(gbest, solns, ITERS - 1)
    dump_code()
    print("training done.")

# ============================================================================
