# Atlas Lab plan (started 2026-12-06)

Goal: find the best combination of techniques for **speed + accuracy on unseen tasks** by trying ideas
on paper first (free, no Claude), and testing for real only the few that win.

## The rule for using Claude (owner's decision, 2026-12-06)
Claude is used only where thinking is needed: research design, building/changing tools, judging results.
Everything repetitive runs as plain programs on the laptop (or on Kaggle's free GPU) **with zero Claude tokens**:
- research library collection: `python lab/library/harvest.py` (free public arXiv + Semantic Scholar data)
- simulator: `python lab/sim/atlas_lab.py` (arithmetic on our own saved test logs)
- Kaggle experiments: run on Kaggle's computer; Claude only prepares them and reads the result line
- real Atlas test runs: the free local Qwen brain (electricity only)

## Three parts
1. **Research library** (`lab/library/`)
   - `harvest.py` collects paper titles, links and summaries from arXiv for ~90 topics in 9 areas
     (accuracy/agents, speed/decoding, memory/caching, compression, hardware, systems/communication,
     learning/adaptation, data science/evaluation, sustainability), adds citation counts, ranks them.
   - `CORE.md`: the hand-picked landmark papers and what each could mean for Atlas.
   - Re-run any time to refresh; it is incremental.
2. **Simulator** (`lab/sim/`)
   - Built on the ~55 real task runs already logged (Fresh-12, Fresh-B on 4B and 8B): their step timings
     and the exact reasons each task failed.
   - Speed part: fitted from measured step times (reading and writing rates per brain).
   - Accuracy part: each technique has a stated chance of catching and fixing each kind of failure
     (missing fact, wrong code, invented number, wrong form, wrong data rows). Those chances are
     **estimates with ranges**, labelled measured / paper / guess.
   - Searches every combination, reports best trade-offs (right answers vs minutes vs false "OK"),
     and which uncertain estimate is most worth a real test.
   - Every real test result goes back into `lab/sim/evidence.json` so the simulator stays honest.
3. **Experiments**
   - Kaggle (free GPU, ~30 h/week, 34 min used): next g (8x smaller short-term memory), f2 (cheaper skip
     preview), then b (water-filling planes). Owner pastes one line; Kaggle runs them in the background.
   - Laptop: only the top 2-3 combinations from the simulator, on a NEW sealed exam (Fresh-B is spent).

## Order
1. Library harvester running in background, CORE.md written.
2. Simulator v1 built, run in background, results in `lab/sim/results/`.
3. Kaggle g + f2 (+ b) queued as one background "Save & Run All" job.
4. Owner reviews the ranking; we pick what to build; new sealed exam; real test of the winners.

## Honesty limits
- The simulator ranks ideas; it cannot prove that the AI's retry will be right. Winners still need a real test.
- Estimates marked "guess" are mine and can be wrong; the report shows which ones matter most.
