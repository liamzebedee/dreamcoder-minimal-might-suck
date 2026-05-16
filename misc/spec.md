# minDreamCoder — single file, tinygrad/micrograd style

Implement a minimal DreamCoder in one Python file. PyTorch + numpy + stdlib only.
Style: karpathy's minGPT / tinygrad. No premature abstraction, no generic frameworks,
no classes that could be functions, no helpers used once. Inline aggressively.
Comment the math, not the syntax. Target: ~500-700 lines.

## Hard constraints
- Single .py file.
- Runs end-to-end in <3 min wall-clock on an RTX 3090.
- Shows learning: tasks-solved-per-iteration must increase across wake-sleep iters.
- No CLI flags beyond --seed.

## Domain: typed list manipulation

DSL primitives (exactly these, no more):
  values:   0, 1, -1
  arith:    +, -, *, mod
  bool:     eq, lt, gt, not
  list:     head, tail, cons, nil, length, range, map, filter, fold
  control:  if, lambda (de Bruijn indices), apply

Types: int, bool, list[int], (a -> b). Simple HM-style type inference at
enumeration time; never generate ill-typed candidates. Type-directed search
is the single most important pruning trick — do it properly.

## Tasks
Hardcode ~30 list tasks of increasing difficulty as (name, type_sig, examples) tuples.
3-5 IO examples each. Coverage:
  trivial:  identity, length, head, tail, sum, range_n
  easy:     double_each, increment, keep_evens, max, reverse, last
  medium:   sum_of_squares, count_evens, indices_of_max, running_sum,
            interleave_two_lists, drop_n, take_n
  hard:     sort, dedup, group_consecutive, kth_largest, zip_with_index,
            flatten_one_level, run_length_encode
The hard ones probably won't solve in 3 min. That's fine — they're the headroom.

## Components

### 1. Program representation
S-expressions as nested tuples: ('map', ('lambda', ('+', '$0', '1')), '$inp').
Token vocabulary = primitives + variable refs ($0, $1, $inp) + parens/structure.
~40-token vocab total.

Implement:
  - eval(program, inputs) -> output  (small tree-walking interpreter, ~50 lines)
  - infer_type(program) -> type      (HM unification, ~80 lines)
  - tokenize / detokenize for the recognition model

### 2. Type-directed enumeration with neural guidance
Beam search over partial programs. At each expansion:
  - find the leftmost typed hole
  - candidates = primitives whose return type unifies with the hole's type
  - score each candidate by: log P_lib(prim) + log P_recog(prim | task, partial)
  - keep top-K beams (K=64)
  - when a beam is complete, run it on the task examples
  - solved iff all examples match

Budget: 5000 complete programs evaluated per task per wake phase. Hard cap.

### 3. Recognition model
Small transformer (~200k params):
  - encoder: tokenize task examples as [INPUT] tok tok ... [OUTPUT] tok tok ... [SEP] ...
    for each (input, output) pair, concat all examples
  - decoder: autoregressive over program tokens, cross-attends to encoder
  - 2 layers, 64-dim, 4 heads. AdamW, lr 3e-4.
  - At search time: P_recog(next_prim | task, partial) = softmax over primitives only

### 4. Library prior (frequency-based, no Stitch)
P_lib(prim) = (count(prim in solved programs) + 1) / (total + |prims|)
Plus n-gram boost: track top-5 bigrams from solved programs; treat each as
a single "compound primitive" with its own type signature and frequency.
This is your library learning — crude but functional.

### 5. Wake-sleep loop
for iter in range(8):
    # WAKE
    solved_this_iter = []
    for task in tasks:
        program = beam_search(task, budget=5000)
        if program: solved_this_iter.append((task, program))

    # SLEEP — abstraction
    update_prior(solved_this_iter + all_previously_solved)
    maybe_promote_bigrams_to_compound_prims()

    # SLEEP — dream
    dreams = []
    for _ in range(2000):
        prog = sample_from_prior_typed()    # rejection-sample to a valid program
        try:
            inp = random_input_for_type(prog.input_type)
            out = eval(prog, inp)
            dreams.append((make_task_from_io(prog, inp, out), prog))
        except: pass

    # train recognition on (solved + dreams) mix, 1 epoch
    train_recog(solved_so_far + dreams)

    print(iter, len(solved_this_iter), len(all_solved))

## What to print
Per iteration: iter, solved this iter, total solved, top-3 most-frequent
new bigrams. End: list of (task, program) for everything solved.

## Anti-goals
- No Stitch. No e-graphs. No version-space algebra. No anti-unification.
- No multi-domain support. No graphics. No ARC.
- No checkpointing, no logging framework, no config files.
- No abstract base classes. No factories. No "Module" wrappers around torch.
- No premature parameterization — hardcode hyperparameters in the file.

## Sanity checks the implementation must pass
- Without the recognition model (random scores), should still solve trivials.
- With dreams disabled, should solve fewer tasks per iter — proves dreams help.
- With prior frozen, should solve fewer tasks per iter — proves library helps.
- 3-minute budget is real: profile and cut if simulator/recog eval is the bottleneck.
  Likely fix: batch all candidate-program evaluations across the beam through a
  single vectorized interpreter pass.

https://arxiv.org/pdf/2006.08381
https://proceedings.iclr.cc/paper_files/paper/2024/file/819cebb05f993840e8a52d7564c5c282-Paper-Conference.pdf
