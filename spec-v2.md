# minDreamCoder-Morphogenesis v2 — single file, real-time GPU UI

Implement a minimal DreamCoder-style system for the 3D voxel cell-program
domain below. Single .py file, ~1000-1400 lines. Style: karpathy/tinygrad —
no premature abstraction, no frameworks, write the shaders inline.

Deps: torch, numpy, moderngl, moderngl-window, freetype-py, stitch_core.
Stdlib only otherwise. (moderngl gives you raw OpenGL; moderngl-window gives
you windowing + input. freetype-py is for actual text rendering in GL.)

## Hard constraints
- Single .py file. One command: `python morphocoder.py [--seed N]`.
- <3 min wall-clock on RTX 3090 for the training loop.
- Real-time UI in an OpenGL window. 60fps target. Has to look like a sim,
  not a plot. Instanced cube rendering with proper lighting, dark theme,
  smooth camera orbit, anti-aliased.
- Training runs in a background thread; render loop never blocks on it.
- Mean best-fitness across targets strictly increases over wake-sleep iters.

## Domain

3D voxel world, 32×32×32 grid. Synchronous discrete ticks. Simulation runs
from a single seed cell at origin until fixed point or 50-tick budget. All
candidates evaluated in parallel as a batch dim on the world tensor.

Each cell:
- Position is implicit (its index in the world tensor) and NOT exposed.
  Cells are local — only signals are gradient reads + own state.
- State slots: 4 bool (b0..b3), 4 int (i0..i3), 4 float (f0..f3). Defaults 0/false.
- Gradient slots: 4 named fields (g0..g3). Cell reads local value, emits a source.
- is-seed: bool, true only for the origin cell, persistent.

## DSL (closed vocab, ~60 tokens)

  values:      0, 1, -1, true, false, is-seed
  state:       (get <slot>) | (set! <slot> <expr>)   slot ∈ {b0..b3, i0..i3, f0..f3}
  gradients:   (emit-gradient <gN> <float-expr>)
               (read-gradient <gN>)
  replication: (replicate-toward <dir>)   dir ∈ {+x,-x,+y,-y,+z,-z}
  arith:       + - *   (binary, float)
  compare:     = < > <= >=
  logic:       and or not
  control:     (if c a b) (when c body) (begin ...)

Program = single (begin ...) executed by every live cell every tick.

Type rules (enforced at generation, never produce ill-typed candidates):
arith returns float; compare returns bool; logic returns bool; get returns
slot type; set! requires matching type; if branches must match; replicate
and emit-gradient are statements only valid in begin.

Closed-vocab slot names eliminate the open-vocab problem with no expressive
loss for early targets.

## Targets

12 hardcoded target shapes as 32³ bool arrays (centered):
  trivial: single_cell, line_z_5, line_x_5, plane_xy_3
  easy:    cube_3, rod_z_10, cross_3d, ring_xy
  medium:  cylinder_r2_h10, capped_cylinder, hollow_cube_5
  hard:    helix_h12, cone_h8, branched_rod

## Fitness

  IoU      = sum(min(t, g)) / (sum(max(t, g)) + eps)
  Chamfer  = mean min-dist over surface voxels, normalized
  Score    = IoU - 0.1 * Chamfer

BEST-TICK score over all 50 ticks of a single simulation. A program that
grows the target at tick 22 and overshoots by tick 50 gets high score
and is one mutation (add termination) away from working. Final-tick-only
would call it a failure. This is what makes the landscape hillclimbable.

## Locality caveat

No position primitives → cells must invent coordination via gradients and
inherited state. Cylinder requires marker propagation + gradient-bounded
radial growth + axial termination, all coexisting. Random init mostly
produces blobs in 3 min. Seed the population with hand-written templates:
  - do_nothing
  - seed_replicates_+z_once
  - seed_emits_g0_neighbor_reads
  - rod_via_marker_propagation
  - axis_plus_lateral_growth (close-to-cylinder)
Templates are minimum coordination idioms, not near-solutions. Library
learning later compresses these idioms into reusable abstractions.

## Components

### 1. Tensor substrate simulator (60% of impl effort)

Vectorized over candidates. World tensors:
  occupancy: [B, 32, 32, 32] bool
  state:     [B, 32, 32, 32] per slot type
  gradients: [B, 32, 32, 32, 4] float

Per tick:
  1. Compile program AST once to a sequence of vectorized tensor ops:
     (get b0)            -> read tensor at occupied positions
     (set! b0 expr)      -> compute expr, mask by occupancy, scatter
     (if c a b)          -> torch.where on c mask
     (emit-gradient gN x)-> mark this cell as source of gN with value x
     (read-gradient gN)  -> read field tensor at position
     (replicate-toward d)-> push to replication queue, resolve after eval
  2. Diffuse gradients: 3 iters of g <- 0.5g + 0.5*neighbor_avg + source.
     Approximates isotropic falloff, GPU-native.
  3. Resolve replications: scatter new live voxels into empty neighbors,
     inheriting program + default state. is-seed only on origin.
  4. Record voxel state for trajectory.

Perf target: 1000 candidates × 50 ticks in <2s. Hot loop is step 1.

### 2. Program representation
S-expressions as nested tuples. Closed token vocab ~60 tokens total.

### 3. Population + structural mutation (search)
P=128 programs per target. Each iter:
- Evaluate P × |targets| in one batched sim call
- Moran-style selection: for each i, with prob fitness[i]/max(fitness),
  pick random j, replace pop[j] with mutate(pop[i])
- Mutation ops (sample uniformly):
  - swap primitive for compatible type
  - wrap subtree in (when cond ...) with random cond
  - delete random subtree
  - change slot id (b0 -> b2)
  - change comparator or arith op
  - neural mutation: recognition proposes replacement subtree

### 4. Recognition model
Encoder: nn.Linear(32³, 256) on flattened target. Simple, fine for centered targets.
Decoder: 2-layer transformer, 64-dim, 4 heads, ~300k params total.
Autoregressive over program tokens, conditioned on target embedding.
AdamW, lr 3e-4.

Used for: (a) initial population sampling per target, (b) neural mutation
proposals. NOT used for fitness — fitness always comes from sim.

### 5. Library learning via Stitch
After each wake phase: dump solved programs as stitch lambda-calc strings,
call stitch_core.compress(programs, max_arity=3, iterations=5).
For each abstraction returned:
  - assign id fn_N, infer type sig from body, count usage
  - add to DSL
Rewrite solved programs to use new abstractions before dream phase.

### 6. Wake-sleep loop
for iter in range(8):
    # WAKE
    for target in targets:
        evolve(pop[target], target, generations=20)
    # SLEEP — abstraction
    update_library_via_stitch(all_solved())
    # SLEEP — dream (trajectory yields N pairs per sim)
    dreams = []
    for _ in range(500):
        p = sample_from_prior_typed()
        traj = run_simulator(p, record_every_tick=True)
        for shape_t in traj:
            dreams.append((shape_t, p))
    train_recognition(solved + dreams, epochs=1)
    publish_state_to_renderer()

## UI — the part that has to look cool

ARCHITECTURE:
- Render loop in main thread on its own moderngl context, running 60fps
- Training loop in background thread, writes to a thread-safe `State` object
- Renderer reads from State each frame, never blocks on training

WINDOW LAYOUT:
- 1600×900 default, resizable
- Left 70% of width: voxel card grid
- Right 30%: library panel

VOXEL CARD GRID (left pane):
- 4×3 grid of cards (one per target), each card ~280×280 px viewport
- Each card renders two overlaid voxel structures:
    - target voxels: semi-transparent (alpha 0.25), pale gray, no shading
    - current best grown: opaque, color graded from blue (low fit) -> orange
      (high fit) -> green (>0.95 fit), with Phong shading and slight rim light
- Each card slowly auto-orbits camera around its center (10 deg/sec) so the
  3D structure is readable. Mouse hover pauses orbit; drag rotates manually.
- Card overlay text (top-left): "name | iter N | best fit 0.84"
- Card border: thin (1px), neutral gray, brighter when fitness improved
  this iter

VOXEL RENDERING TECHNIQUE:
- Single cube VAO (8 vertices, 36 indices, normals)
- Per-instance buffer: position (vec3) + color (vec4) + scale (float)
- Build the instance buffer each frame from the State's voxel arrays
  (~100-1000 instances per card, trivial)
- Vertex shader: applies card's per-frame view+projection matrix, computes
  world normal
- Fragment shader: Phong with one directional light + ambient + rim term.
  Output gamma-corrected sRGB.
- MSAA 4x on the default framebuffer.
- Background: dark gray (#16181d) with a faint grid plane at y=0.

LIBRARY PANEL (right pane):
- Vertical scrollable list of library entries, each entry shows:
    - header: "fn_3   used: 12×"   in monospace
    - body: pretty-printed program code with simple syntax highlighting
      (primitives = blue, slots = green, numbers = orange, parens = dim)
- Text rendered via freetype-py: load a monospace font (e.g. JetBrains Mono,
  ship the .ttf or fall back to system mono), bake an atlas texture,
  render glyphs as textured quads through a tiny text shader
- Scroll with mouse wheel when hovering panel

OVERLAY HUD (top-right of window):
- Current iter, wake/sleep phase, elapsed time
- Mean best fitness across all targets, as a number + tiny sparkline drawn
  with line primitives (last N=200 values)

THREAD-SAFE STATE OBJECT:
class State:
    lock: threading.Lock
    iter: int
    phase: str   # "wake" | "abstraction" | "dream" | "idle"
    elapsed: float
    targets: list of {name, target_voxels, best_grown_voxels,
                      best_program, best_fitness, fit_history}
    library: list of {id, body, usage_count}
    fitness_curve: list[float]

Training thread acquires lock for the brief moment of writing each update.
Render thread acquires lock to snapshot what it needs for one frame.

## Sanity checks
- Trivials all solved by iter 1.
- Mean best fit monotonically increasing across iters.
- Library nonempty by iter 3.
- UI stays at 60fps even during heaviest training phase (verify with HUD FPS).
- Disable Stitch -> hards solve worse.
- Disable recognition -> hards solve worse.

## Anti-goals
- No matplotlib. No plotly. No Three.js. No web. No tkinter, Qt, dearpygui.
- No CLI flags beyond --seed.
- No checkpointing, config files, logging frameworks.
- No @dataclass — prefer namedtuples or raw dicts.
- Hardcode hyperparameters; don't parameterize what won't change.
- No CPU fallback for the simulator. GPU only.

## Implementation order (do exactly this)
1. DSL data structures + typed enumeration + interpreter (single program on CPU).
2. Tensor simulator (batched, GPU). Verify against CPU interpreter on small cases.
3. Stub State object, hardcode one fake "target" + "best" voxel grid.
4. moderngl window + cube VAO + instanced render of stub voxels. Get it
   looking right (lighting, AA, dark theme) before any training logic.
5. Card grid layout with viewports + per-card orbit cameras.
6. freetype text rendering for card overlays.
7. Library panel (text only).
8. Population + Moran selection, no recognition, no library — just verify
   trivials solve from templates with continuous fitness.
9. Wire training thread to State, watch the UI update live.
10. Recognition model + neural mutation.
11. Stitch library learning + display in right panel.
12. Dream phase with trajectory pairs.
13. Tune until 3-min budget shows monotonic mean-best-fit increase.

Steps 1-7 are the foundation. Don't write a single line of recognition
or Stitch code before the UI shows fake voxel cards rendering at 60fps.
