# minDreamCoder — a minimal DreamCoder in one file.
#
# Wake-sleep program synthesis over a typed list DSL. No recursion primitive:
# all iteration goes through map/filter/fold/range, so e.g. reverse is
# fold (\x acc -> cons x acc) nil. Type-directed beam search is the workhorse;
# a tiny transformer (recognition model) and a frequency prior steer it.
#
# Usage: python mindreamcoder.py [--seed N]

import sys, math, random, time, heapq
from functools import reduce
import torch, torch.nn as nn

# ----- toggles for the spec's sanity checks (hardcoded, no CLI) ---------------
USE_RECOG  = True    # False -> random recognition scores
USE_DREAMS = True    # False -> no dream tasks in recog training
USE_PRIOR  = True    # False -> prior frozen at uniform

SEED = 0
for i, a in enumerate(sys.argv):
    if a == "--seed": SEED = int(sys.argv[i + 1])
random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# 1. Types  (HM: 'int' | 'bool' | 'list' | ('->',a,b) | ('v',id))
# ============================================================================
INT, BOOL, LST = "int", "bool", "list"
def ARR(*ts):                       # ARR(a,b,c) == a -> b -> c
    t = ts[-1]
    for a in reversed(ts[:-1]): t = ("->", a, t)
    return t

_vc = [0]
def fresh():
    _vc[0] += 1; return ("v", _vc[0])

def walk(t, s):                     # follow substitution chain
    while isinstance(t, tuple) and t[0] == "v" and t[1] in s: t = s[t[1]]
    return t

def unify(a, b, s):
    a, b = walk(a, s), walk(b, s)
    if a == b: return s
    if isinstance(a, tuple) and a[0] == "v": return {**s, a[1]: b}
    if isinstance(b, tuple) and b[0] == "v": return {**s, b[1]: a}
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == "->" == b[0]:
        s = unify(a[1], b[1], s)
        return None if s is None else unify(a[2], b[2], s)
    return None

def subst(t, s):
    t = walk(t, s)
    if isinstance(t, tuple) and t[0] == "->":
        return ("->", subst(t[1], s), subst(t[2], s))
    return t

def instantiate(t, m):              # rename scheme vars to fresh ones
    if isinstance(t, tuple) and t[0] == "v":
        if t[1] not in m: m[t[1]] = fresh()
        return m[t[1]]
    if isinstance(t, tuple) and t[0] == "->":
        return ("->", instantiate(t[1], m), instantiate(t[2], m))
    return t

# ============================================================================
# 2. DSL primitives:  name -> (type-scheme, curried-eval-fn)
# ============================================================================
MAXLEN = 64                         # eval guards: keep values bounded
def _rng(n):
    if not (0 <= n <= MAXLEN): raise ValueError
    return list(range(n))
def _cons(h):
    def f(t):
        if len(t) >= MAXLEN: raise ValueError
        return [h] + t
    return f
def _fold(f):
    return lambda z: lambda l: reduce(lambda acc, x: f(x)(acc), l, z)

PV = ("v", -1)                      # the polymorphic var used by if / fold
PRIMS = {
    "0":   (INT,  0),  "1": (INT, 1),  "-1": (INT, -1),  "nil": (LST, []),
    "+":   (ARR(INT, INT, INT),  lambda a: lambda b: max(-1e6, min(1e6, a + b))),
    "-":   (ARR(INT, INT, INT),  lambda a: lambda b: a - b),
    "*":   (ARR(INT, INT, INT),  lambda a: lambda b: a * b if abs(a*b) < 1e9 else (_ for _ in ()).throw(ValueError())),
    "mod": (ARR(INT, INT, INT),  lambda a: lambda b: a % b if b != 0 else (_ for _ in ()).throw(ValueError())),
    "eq":  (ARR(INT, INT, BOOL), lambda a: lambda b: a == b),
    "lt":  (ARR(INT, INT, BOOL), lambda a: lambda b: a < b),
    "gt":  (ARR(INT, INT, BOOL), lambda a: lambda b: a > b),
    "not": (ARR(BOOL, BOOL),     lambda a: not a),
    "head":(ARR(LST, INT),       lambda l: l[0] if l else (_ for _ in ()).throw(ValueError())),
    "tail":(ARR(LST, LST),       lambda l: l[1:]),
    "cons":(ARR(INT, LST, LST),  _cons),
    "length":(ARR(LST, INT),     lambda l: len(l)),
    "range":(ARR(INT, LST),      _rng),
    "map": (ARR(ARR(INT, INT),  ARR(LST, LST)), lambda f: lambda l: [f(x) for x in l]),
    "filter":(ARR(ARR(INT, BOOL), ARR(LST, LST)), lambda f: lambda l: [x for x in l if f(x)]),
    "fold":(ARR(ARR(INT, PV, PV), ARR(PV, ARR(LST, PV))), _fold),
    "if":  (ARR(BOOL, PV, ARR(PV, PV)), None),   # special-form: lazy in eval
}
PRIM_NAMES = list(PRIMS)
POLY = {"if", "fold"}

# ============================================================================
# 3. Interpreter.  Programs are tuples: leaves are strings (prim / '$i'),
#    ('lambda', body), ('app', f, x).  de Bruijn: $0 is innermost binder.
# ============================================================================
def ev(t, env):
    if isinstance(t, str):
        if t == "nil": return []
        if t in ("0", "1", "-1"): return int(t)
        if t[0] == "$": return env[int(t[1:])]
        return PRIMS[t][1]
    if t[0] == "lambda":
        return lambda a, b=t[1], e=env: ev(b, [a] + e)
    # ('app', ...) — flatten the spine so 'if' can stay lazy
    head, args = t, []
    while isinstance(head, tuple) and head[0] == "app":
        args.append(head[2]); head = head[1]
    args.reverse()
    if head == "if":
        return ev(args[1], env) if ev(args[0], env) else ev(args[2], env)
    f = ev(head, env)
    for a in args: f = f(ev(a, env))
    return f

def run(prog, inp):                 # prog is a 1-arg function; apply to input
    return ev(("app", prog, _lit(inp)), [])

def _lit(v):                        # embed a concrete python value as a thunk
    return ("__const__", v)

_ev_orig = ev
def ev(t, env):                                     # noqa: F811  (extend ev)
    if isinstance(t, tuple) and t and t[0] == "__const__": return t[1]
    return _ev_orig(t, env)

# ----- standalone HM inference (spec requires it; used by sanity check) ------
def infer(t, ctx, s):
    if isinstance(t, str):
        if t == "nil": return LST, s
        if t in ("0", "1", "-1"): return INT, s
        if t[0] == "$": return ctx[int(t[1:])], s
        return instantiate(PRIMS[t][0], {}), s
    if t[0] == "lambda":
        a = fresh(); bt, s = infer(t[1], [a] + ctx, s)
        return ("->", a, bt), s
    ft, s = infer(t[1], ctx, s)
    xt, s = infer(t[2], ctx, s)
    r = fresh()
    s = unify(ft, ("->", xt, r), s)
    if s is None: raise TypeError
    return r, s

# ============================================================================
# 4. Type-directed enumeration with neural + prior guidance (beam search)
# ============================================================================
class Hole:
    __slots__ = ("ty", "ctx")
    def __init__(self, ty, ctx): self.ty, self.ctx = ty, ctx

def first_hole(t):                  # leftmost hole in preorder, or None
    if isinstance(t, Hole): return t
    if isinstance(t, tuple) and t and t[0] in ("lambda", "app"):
        for c in t[1:]:
            h = first_hole(c)
            if h is not None: return h
    return None

def fill(t, target, repl):          # functional replace of the leftmost hole
    if t is target: return repl, True
    if isinstance(t, tuple) and t and t[0] in ("lambda", "app"):
        out, done = [t[0]], False
        for c in t[1:]:
            if not done:
                c, done = fill(c, target, repl)
            out.append(c)
        return tuple(out), done
    return t, False

def candidates(h, s):
    """Ways to fill hole h under subst s -> list of (tree, new_s, head_tok)."""
    ty = subst(h.ty, s)
    out = []
    if isinstance(ty, tuple) and ty[0] == "->":          # introduce a lambda
        body = Hole(ty[2], [ty[1]] + h.ctx)
        out.append((("lambda", body), s, "lambda"))
    # leaves: primitives + in-scope variables
    leaves = [(n, PRIMS[n][0], n) for n in PRIM_NAMES]
    leaves += [(f"$ {i}", h.ctx[i], "$") for i in range(len(h.ctx))]
    for tok, sch, lib in leaves:
        it = instantiate(sch, {}) if (tok in POLY) else \
             (instantiate(sch, {}) if isinstance(sch, tuple) else sch)
        # try applying 0..k args until the result type unifies with the hole
        argts, ret = [], it
        while True:
            s2 = unify(ret, ty, dict(s))
            if s2 is not None:
                node = tok.replace(" ", "") if tok.startswith("$") else tok
                for at in argts: node = ("app", node, Hole(at, h.ctx))
                out.append((node, s2, lib))
            if isinstance(ret, tuple) and ret[0] == "->":
                argts.append(ret[1]); ret = ret[2]
            else:
                break
    return out

def size(t):
    if isinstance(t, Hole): return 1
    if isinstance(t, tuple) and t and t[0] in ("lambda", "app"):
        return 1 + sum(size(c) for c in t[1:])
    return 1

K, MAX_SIZE = 64, 14
def beam_search(task, P, recog, budget=5000):
    prior, pbonus = P.lp, P.bonus
    _, tsig, exs = task
    root = Hole(tsig, [])
    beam = [(0.0, 0, root, {})]                  # (score, tiebreak, tree, subst)
    tie, evaluated = 0, 0
    while beam and evaluated < budget:
        # batch recognition over all beam prefixes for this expansion round
        rscore = recog(task, [b[2] for b in beam]) if USE_RECOG else \
                 [{} for _ in beam]
        nxt = []
        for (sc, _, tree, s), rs in zip(beam, rscore):
            h = first_hole(tree)
            pfx = [t for t in lin_prefix(tree) if t != "app"]
            prev = pfx[-1] if pfx else "<bos>"
            for node, s2, lib in candidates(h, s):
                nt, _ = fill(tree, h, node)
                if size(nt) > MAX_SIZE: continue
                placed = lin(node)[0]
                ns = (sc + prior(lib)
                      + 0.5 * rs.get(lib if lib != "$" else "$0", 0.0)
                      + pbonus(prev, placed))
                if first_hole(nt) is None:           # complete program
                    evaluated += 1
                    if solves(nt, exs): return nt, evaluated
                    if evaluated >= budget: break
                else:
                    tie += 1
                    nxt.append((ns, tie, nt, s2))
        nxt.sort(key=lambda x: -x[0])
        beam = nxt[:K]
    return None, evaluated

def solves(prog, exs):
    for inp, out in exs:
        try:
            if run(prog, inp) != out: return False
        except Exception:
            return False
    return True

# ============================================================================
# 5. Library prior (frequency + bigram-as-compound, no Stitch)
# ============================================================================
class Prior:
    def __init__(self):
        self.count = {n: 0 for n in PRIM_NAMES}
        self.count["lambda"] = self.count["$"] = 0
        self.total = 0
        self.bigrams = {}            # (a,b) -> count over the primitive stream
        self.compound = set()        # top-5 promoted -> scoring bonus

    def lp(self, tok):               # log P_lib(tok)
        if not USE_PRIOR: return -math.log(len(self.count))
        n = len(self.count)
        return math.log((self.count.get(tok, 0) + 1) / (self.total + n))

    def update(self, solved):
        for tok in self.count: self.count[tok] = 0
        self.total = 0; self.bigrams = {}
        for _, prog in solved:
            toks = lin(prog)
            for t in toks:
                k = "$" if t[0] == "$" else t
                if k in self.count: self.count[k] += 1; self.total += 1
            # bigrams over the *primitive* stream (drop structural 'app')
            ps = [t for t in toks if t != "app"]
            for a, b in zip(ps, ps[1:]):
                self.bigrams[(a, b)] = self.bigrams.get((a, b), 0) + 1
        # promote top-5 bigrams to compound primitives (their own frequency)
        self.compound = {k for k, _ in self.top_bigrams(5)}

    def bonus(self, prev, tok):      # +log-freq if (prev,tok) is a compound
        if not USE_PRIOR or (prev, tok) not in self.compound: return 0.0
        return math.log(self.bigrams[(prev, tok)] + 1)

    def top_bigrams(self, k=3):
        return sorted(self.bigrams.items(), key=lambda x: -x[1])[:k]

# ============================================================================
# 6. Recognition model — tiny encoder/decoder transformer (~200k params)
# ============================================================================
# program-token vocab (decoder side)
DVOC = ["<pad>", "<bos>", "?"] + PRIM_NAMES + ["$0", "$1", "$2", "$3",
                                               "lambda", "app"]
D2I = {t: i for i, t in enumerate(DVOC)}
# task-IO vocab (encoder side): structural + small int range
EVOC = ["<pad>", "[INP]", "[OUT]", "[SEP]", "[LB]", "[RB]", "[BIG]"] + \
       [f"n{v}" for v in range(-20, 21)]
E2I = {t: i for i, t in enumerate(EVOC)}

def lin(t):                          # program -> preorder token list
    if isinstance(t, Hole): return ["?"]
    if isinstance(t, str): return [t]
    if t[0] == "lambda": return ["lambda"] + lin(t[1])
    return ["app"] + lin(t[1]) + lin(t[2])

def lin_prefix(t):                   # tokens strictly before the first hole
    out = []
    def rec(x):
        if isinstance(x, Hole): raise StopIteration
        if isinstance(x, str): out.append(x); return
        if x[0] == "lambda": out.append("lambda"); rec(x[1])
        else: out.append("app"); rec(x[1]); rec(x[2])
    try: rec(t)
    except StopIteration: pass
    return out

def enc_val(v, acc):
    if isinstance(v, list):
        acc.append("[LB]")
        for x in v: enc_val(x, acc)
        acc.append("[RB]")
    else:
        acc.append(f"n{v}" if -20 <= v <= 20 else "[BIG]")

def enc_task(task):
    acc = []
    for inp, out in task[2]:
        acc.append("[INP]"); enc_val(inp, acc)
        acc.append("[OUT]"); enc_val(out, acc); acc.append("[SEP]")
    ids = [E2I.get(t, 0) for t in acc][:256]
    return ids

class Recog(nn.Module):
    def __init__(self, d=64, h=4, L=2):
        super().__init__()
        self.te = nn.Embedding(len(EVOC), d)
        self.td = nn.Embedding(len(DVOC), d)
        self.pe = nn.Parameter(torch.randn(256, d) * .02)
        self.pd = nn.Parameter(torch.randn(64, d) * .02)
        el = nn.TransformerEncoderLayer(d, h, 2 * d, batch_first=True)
        dl = nn.TransformerDecoderLayer(d, h, 2 * d, batch_first=True)
        self.enc = nn.TransformerEncoder(el, L)
        self.dec = nn.TransformerDecoder(dl, L)
        self.out = nn.Linear(d, len(DVOC))

    def encode(self, eids, emask):
        x = self.te(eids) + self.pe[:eids.size(1)]
        return self.enc(x, src_key_padding_mask=~emask)

    def forward(self, eids, emask, dids):
        mem = self.encode(eids, emask)
        y = self.td(dids) + self.pd[:dids.size(1)]
        m = nn.Transformer.generate_square_subsequent_mask(
            dids.size(1)).to(dids.device)
        y = self.dec(y, mem, tgt_mask=m, memory_key_padding_mask=~emask)
        return self.out(y)

RM = Recog().to(DEV)
OPT = torch.optim.AdamW(RM.parameters(), lr=3e-4)

def pad(seqs, n=0):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [n] * (m - len(s)) for s in seqs])

@torch.no_grad()
def recog_scores(task, trees):
    """For each partial tree: dict tok -> log P(next preorder token)."""
    RM.eval()
    e = enc_task(task)
    eids = pad([e]).to(DEV); emask = eids != 0
    pres = [[D2I["<bos>"]] + [D2I.get(t, D2I["?"]) for t in lin_prefix(tr)]
            for tr in trees]
    dids = pad(pres).to(DEV)
    mem = RM.encode(eids, emask).expand(len(trees), -1, -1)
    y = RM.td(dids) + RM.pd[:dids.size(1)]
    m = nn.Transformer.generate_square_subsequent_mask(
        dids.size(1)).to(DEV)
    logp = torch.log_softmax(
        RM.out(RM.dec(y, mem, tgt_mask=m,
                      memory_key_padding_mask=~emask.expand(len(trees), -1))),
        -1)
    out = []
    for i, p in enumerate(pres):
        lp = logp[i, len(p) - 1]
        out.append({t: lp[D2I[t]].item() for t in DVOC if t in D2I})
    return out

def train_recog(data, epochs=1):
    if not data: return
    RM.train()
    random.shuffle(data)
    for _ in range(epochs):
        for i in range(0, len(data), 32):
            batch = data[i:i + 32]
            E = pad([enc_task(t) for t, _ in batch]).to(DEV)
            em = E != 0
            seqs = [[D2I["<bos>"]] +
                    [D2I.get(x if x[0] != "$" else "$0", D2I["?"])
                     for x in lin(p)] for _, p in batch]
            seqs = [s[:64] for s in seqs]
            Dt = pad(seqs).to(DEV)
            logits = RM(E, em, Dt[:, :-1])
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, len(DVOC)), Dt[:, 1:].reshape(-1),
                ignore_index=0)
            OPT.zero_grad(); loss.backward(); OPT.step()

# ============================================================================
# 7. Dreaming — rejection-sample typed programs from the prior, run them
# ============================================================================
def sample_prog(ty, ctx, prior, depth):
    if depth <= 0: raise ValueError
    if isinstance(ty, tuple) and ty[0] == "->":
        return ("lambda", sample_prog(ty[2], [ty[1]] + ctx, prior, depth - 1))
    opts = []
    for n in PRIM_NAMES:
        it = instantiate(PRIMS[n][0], {})
        argts, ret = [], it
        while True:
            if unify(ret, ty, {}) is not None:
                opts.append((n, list(argts), math.exp(prior.lp(n))))
            if isinstance(ret, tuple) and ret[0] == "->":
                argts.append(ret[1]); ret = ret[2]
            else: break
    for i, t in enumerate(ctx):
        if unify(t, ty, {}) is not None: opts.append((f"${i}", [], .3))
    if not opts: raise ValueError
    name, argts, _ = random.choices(opts, weights=[o[2] for o in opts])[0]
    node = name
    for at in argts:
        node = ("app", node, sample_prog(at, ctx, prior, depth - 1))
    return node

def rand_input(ty):
    if ty == INT:  return random.randint(-5, 9)
    if ty == BOOL: return random.choice([True, False])
    return [random.randint(-5, 9) for _ in range(random.randint(0, 6))]

def _ok(v):                          # well-formed int / list[int] only
    return type(v) is int or (type(v) is list and all(type(x) is int for x in v))

def dream(prior, n=2000):
    out = []
    for _ in range(n):
        try:
            it, ot = LST, random.choice([INT, LST])
            prog = sample_prog(("->", it, ot), [], prior, 6)
            ex = []
            for _ in range(4):
                x = rand_input(it); ex.append((x, run(prog, x)))
            if all(_ok(o) for _, o in ex):
                out.append((("dream", ("->", it, ot), ex), prog))
        except Exception:
            pass
    return out

# ============================================================================
# 8. Tasks  (name, type_sig, [(input, output), ...])
# ============================================================================
def mk(name, sig, fn, ins):
    return (name, sig, [(i, fn(i)) for i in ins])

L = [[3, 1, 2], [5], [], [4, 2, 7, 1], [2, 2, 3]]
I5 = [3, 0, 5, -2, 4]
TASKS = [
    # trivial
    mk("identity",  ARR(LST, LST), lambda l: l, L),
    mk("length",    ARR(LST, INT), lambda l: len(l), L),
    mk("head",      ARR(LST, INT), lambda l: l[0] if l else 0, [x for x in L if x]),
    mk("tail",      ARR(LST, LST), lambda l: l[1:], L),
    mk("sum",       ARR(LST, INT), lambda l: sum(l), L),
    mk("range_n",   ARR(INT, LST), lambda n: list(range(n)), [0, 1, 3, 5]),
    # easy
    mk("double_each", ARR(LST, LST), lambda l: [x * 2 for x in l], L),
    mk("increment",   ARR(LST, LST), lambda l: [x + 1 for x in l], L),
    mk("keep_evens",  ARR(LST, LST), lambda l: [x for x in l if x % 2 == 0], L),
    mk("maximum",     ARR(LST, INT), lambda l: max(l) if l else 0, [x for x in L if x]),
    mk("reverse",     ARR(LST, LST), lambda l: l[::-1], L),
    mk("last",        ARR(LST, INT), lambda l: l[-1] if l else 0, [x for x in L if x]),
    # medium
    mk("sum_of_squares", ARR(LST, INT), lambda l: sum(x * x for x in l), L),
    mk("count_evens",    ARR(LST, INT), lambda l: sum(1 for x in l if x % 2 == 0), L),
    mk("running_sum",    ARR(LST, LST),
       lambda l: [sum(l[:i + 1]) for i in range(len(l))], L),
    mk("drop1",          ARR(LST, LST), lambda l: l[1:], L),
    mk("add_index",      ARR(LST, LST),
       lambda l: [x + i for i, x in enumerate(l)], L),
    mk("squares_to_n",   ARR(INT, LST),
       lambda n: [i * i for i in range(n)], [0, 2, 4, 5]),
    mk("count_positive", ARR(LST, INT), lambda l: sum(1 for x in l if x > 0),
       [[1, -2, 3], [-1, -2], [4, 0, -5, 6], [0], []]),
    # hard (headroom — may not solve in budget)
    mk("dedup_adj",   ARR(LST, LST),
       lambda l: [x for i, x in enumerate(l) if i == 0 or l[i - 1] != x],
       [[1, 1, 2, 2, 3], [4, 4, 4], [1, 2, 3], []]),
    mk("decrement",   ARR(LST, LST), lambda l: [x - 1 for x in l], L),
    mk("max_minus_min", ARR(LST, INT),
       lambda l: (max(l) - min(l)) if l else 0, [x for x in L if x]),
    mk("sum_evens",   ARR(LST, INT),
       lambda l: sum(x for x in l if x % 2 == 0), L),
    mk("neg_each",    ARR(LST, LST), lambda l: [-x for x in l], L),
    mk("prod",        ARR(LST, INT),
       lambda l: reduce(lambda a, b: a * b, l, 1), L),
    mk("zip_sum_self", ARR(LST, LST), lambda l: [x + x for x in l], L),
    mk("len_plus_one", ARR(LST, INT), lambda l: len(l) + 1, L),
    mk("first_or_zero", ARR(LST, INT), lambda l: l[0] if l else 0, L),
    mk("evens_up_to_n", ARR(INT, LST),
       lambda n: [x for x in range(n) if x % 2 == 0], [0, 3, 6, 8]),
    mk("triple_each", ARR(LST, LST), lambda l: [x * 3 for x in l], L),
]

# ============================================================================
# 9. Wake-sleep loop
# ============================================================================
def main():
    prior = Prior()
    rec = recog_scores if USE_RECOG else (lambda t, ts: [{} for _ in ts])
    by_name = {t[0]: t for t in TASKS}
    all_solved, solns = {}, {}
    print(f"device={DEV}  tasks={len(TASKS)}  "
          f"recog={USE_RECOG} dreams={USE_DREAMS} prior={USE_PRIOR}\n")
    t0 = time.time()
    for it in range(8):
        solved_now = []                  # re-run ALL tasks every iter (spec loop)
        for task in TASKS:
            prog, _ = beam_search(task, prior, rec, budget=5000)
            if prog is not None:
                solved_now.append((task, prog))
                all_solved[task[0]] = True; solns[task[0]] = prog
        # SLEEP — abstraction (prior + bigram promotion)
        solved_pairs = [(by_name[n], solns[n]) for n in solns]
        prior.update(solved_pairs)
        top = prior.top_bigrams(3)
        # SLEEP — dream + train recognition
        dreams = dream(prior) if USE_DREAMS else []
        train_recog(solved_pairs + dreams, epochs=1)
        print(f"iter {it}  solved_this_iter={len(solved_now):2d}  "
              f"total={len(all_solved):2d}  "
              f"t={time.time() - t0:5.1f}s  "
              f"top_bigrams={[ ' '.join(b)+f'×{c}' for b,c in top]}")
    print(f"\n=== solved {len(solns)}/{len(TASKS)} in "
          f"{time.time() - t0:.1f}s ===")
    for name in (t[0] for t in TASKS):
        if name in solns:
            print(f"  {name:18s} {' '.join(lin(solns[name]))}")

if __name__ == "__main__":
    main()
