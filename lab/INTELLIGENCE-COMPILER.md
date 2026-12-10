# Intelligence Compiler: brief design (2026-12-06)

Goal: turn any request into a plan of small steps and spend AI only where thinking is really needed.
Inspired by LLMCompiler (parallel tool plans), DSPy (compiled prompts), PAL (code does maths), Voyager (skill
library), and classic compiler ideas. Simulator keys in `code` style (lab/sim/atlas_lab.py).

## How it works
1. **Parse**: the request becomes a goal + inputs (files, names, numbers, limits) found by code where possible.
2. **Plan**: the planner picks a recipe from the block library (reply-to-client, quote, post-pack, fix-code ...).
   Unknown shape → the brain writes a plan, but only from library blocks.
3. **Label every step**: `CODE` (read, compute, format, check, send-to-file), `FILL` (AI fills a small blank:
   one sentence, one choice), `THINK` (AI writes freely; small brain first, big brain if a check fails).
4. **Type-check**: each step's output has a type (date, price, name list, table, code that must pass tests);
   code checks it before the next step runs.
5. **Run**: independent steps run in parallel; only the lines each step needs are passed to it.
6. **Verify + certify**: the fact ledger ticks every required fact; result is "verified" or "not verified: X".
7. **Learn**: a run that passes (and the owner approves) is saved as a compiled plan; similar tasks reuse it.

## Compiler ideas carried over (new for Atlas; all simulated, none built yet)
| Idea from compilers | For Atlas | Sim key |
|---|---|---|
| Whole compiler (steps labelled CODE/FILL/THINK) | Most words written by code; AI only fills blanks | `compiler` |
| Type checking | Every step's output checked by type before it is used | `typed_steps` |
| Dead-code elimination | Each step sees only the lines it needs (context slicing) | `context_slice` |
| JIT / plan cache | Similar task → reuse the compiled plan, AI only for new blanks | `plan_cache` |
| Constant folding / partial evaluation | Facts pulled out of files when they are saved, not when asked | `precompute_facts` |
| Parallel scheduling (LLMCompiler) | Independent steps at the same time; tools start early | `parallel_steps` |
| Profile-guided optimisation | Steps that often fail are routed to the stronger brain automatically | `pgo_routing` |
| Better machine code | Water-filling bit planes (Kaggle b PASSED: same quality with ~1.1 fewer bits per weight) need a custom kernel | `planes_kernel` |

## Limits (honest)
- Planning a brand-new task is itself thinking; a wrong plan gives a wrong answer. The checks and the certificate
  are what make that safe.
- The general version ("least AI for any task") is an open research problem. Ours is limited to the owner's
  kinds of work: content, sales, small code jobs.
- `planes_kernel` was compared against plain rounding, not llama.cpp's own smarter formats, and would need weeks
  of kernel work; its speed on this laptop is unknown (the lattice lesson: smaller can be slower).
