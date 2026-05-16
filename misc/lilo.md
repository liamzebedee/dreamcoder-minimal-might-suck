No, vanilla DreamCoder doesn't. Abstractions are named `#0`, `#1`, `fn_3`, etc. — sequential opaque IDs. Same with Stitch in isolation: returns lambda bodies with numeric handles.

When I wrote "polygon" earlier I was being illustrative — the actual library entry is `fn_3 = (lambda (n d) (repeat n (forward d) (turn (/ 360 n))))`. Humans labeling DreamCoder's discovered libraries name them post-hoc for papers and figures; the system itself doesn't.

**LILO is exactly the fix.** Its main addition over DreamCoder is **AutoDoc**: after Stitch extracts an abstraction, an LLM looks at the body plus a sample of usage contexts and assigns a name + docstring. So `fn_3` becomes `polygon(sides, length)` with a one-line description. LILO integrates a compression algorithm called Stitch with LLM-generated auto-documentation to produce an interpretable library of abstractions, finding that AutoDoc boosts performance by helping LILO's synthesizer interpret and deploy learned abstractions.

Two practical reasons naming matters beyond aesthetics:
1. **The recognition model proposes tokens by ID.** If `fn_3` and `fn_17` have similar usage, the model conflates them. Named, well-typed entries are more separable in the proposal distribution.
2. **LLM-as-mutator (if you go that route) needs readable code.** An LLM proposing edits to `(fn_3 (fn_7 5) (fn_2 3))` does much worse than to `(grid (square 5) (row 3))`.

For your domain: when you do Stitch on your solved shape programs and want to display/debug the discovered library, plan from the start to either auto-name with an LLM call per abstraction (one shot, cheap) or manually inspect and label. The numeric handles work for the algorithm but make debugging painful.
