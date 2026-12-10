# Core papers: the landmark ideas and what they mean for Atlas

Hand-picked from what Claude knows (to mid-2026). The big automatic list is INDEX.md (collected by harvest.py).
Status: ✅ in Atlas · 🧪 tested here · ❌ tested, lost here · ⏳ not tried · 🔭 watch (needs things we lack)
"Sim" = the technique key inside lab/sim/atlas_lab.py.

## A. Getting unseen tasks right
| Paper (year) | Idea in plain words | For Atlas | Status / Sim |
|---|---|---|---|
| Voyager, Wang et al. (2023) | An agent builds a library of tested skills and combines them for new tasks | "Lego blocks": a new task = new combination of known, tested blocks | ⏳ `blocks` |
| ReAct, Yao et al. (2022) | Think, act with a tool, look at the result, repeat | Atlas's step loop already works this way | ✅ |
| Reflexion, Shinn et al. (2023) | After a failure the AI writes itself a lesson and reads it next time | Learn from the owner's fixes, no training | ⏳ `lessons` |
| PAL / Program-of-Thoughts, Gao et al.; Chen et al. (2022) | The AI writes small code for maths instead of guessing | "Figures by code" (started) | ✅ partly / `figures_code` |
| CodeT, Chen et al. (2022); AlphaCode, Li et al. (2022) | Write several solutions + tests, keep the one the tests agree on | Better code tasks (our weakest: 0/4 on Fresh-B) | 🧪 best-of-4 (no gain alone) / `code_select` |
| Self-Consistency, Wang et al. (2022) | Ask several times, take the majority | Cheap honesty signal: disagreement means "unsure" | ⏳ `agree_check` |
| Semantic Entropy, Farquhar et al., *Nature* (2024) | Measure disagreement in *meaning* to detect made-up answers | "Not verified" flag | ⏳ `agree_check` |
| Conformal Language Modeling, Quach et al. (2023) | Statistical guarantee on how often "verified" is wrong | A trustworthy "verified" label | ⏳ `certificate` |
| Let's Verify Step by Step, Lightman et al. (2023) | A checker that grades each step, not only the end | Step checklists | ⏳ `fact_ledger` |
| DSPy, Khattab et al. (2023) | A program auto-tunes prompts and examples from past tasks | Tune Atlas's prompts on many tasks at once (anti over-fit) | ⏳ `prompt_compile` |
| RAG, Lewis et al. (2020); Self-RAG, Asai et al. (2023) | Fetch the right facts before writing | Fixes "picked the wrong file" (cause #4) | ⏳ `retrieval_pick` |
| Toolformer, Schick et al. (2023) | The model learns when to call tools | Later phase (training) | 🔭 |
| Test-time compute scaling, Snell et al. (2024) | Spend more thinking only on hard questions | Escalate to the bigger brain only when a check fails | ⏳ `escalate_8b` |
| SWE-bench, Jimenez et al. (2023) | Real-world coding exam | Method for our sealed exams | ✅ method |

## B. Writing faster
| Paper (year) | Idea | For Atlas | Status / Sim |
|---|---|---|---|
| Speculative decoding, Leviathan et al.; Chen et al. (2023) | Small model guesses, big model checks many words at once | +10–30% here | 🧪 |
| Medusa, Cai et al. (2024); EAGLE-1/2/3, Li et al. (2024–25) | Extra "guess heads" on the big model itself, 2–3x on GPUs | Simulate on our CPU first; needs a head trained for Qwen3 | ⏳ `eagle` |
| Lookahead decoding, Fu et al. (2024) | Guess and check without a second model | Cheap to try in llama.cpp | ⏳ |
| Multi-token prediction, Gloeckle et al. (2024) | Train the model to say several words per step | Needs training | 🔭 |
| Prompt-lookup / copy decoding (Saxena 2023; llama.cpp n-gram) | Copy words that already exist in the input | Edits and replies reuse lots of input | 🧪 small test / `copy_decode` |
| Grammar-constrained decoding (llama.cpp GBNF; Outlines, Willard & Louf 2023) | Fixed parts never generated; format always right | "Fill-in skeletons" | ⏳ `skeleton` |
| Diffusion LMs: LLaDA (2025), Mercury (2025) | Write many words in parallel, refine | Too new for our engine | 🔭 |
| Pulse decoding (ours) | Big brain steers the small one | Lost | ❌ |

## C. Never re-read (memory and caching)
| Paper (year) | Idea | For Atlas | Status / Sim |
|---|---|---|---|
| PagedAttention / vLLM, Kwon et al. (2023) | Manage short-term memory like computer memory pages | Server-side; ideas for saved reading | 🔭 |
| RadixAttention / SGLang, Zheng et al. (2023) | Automatically reuse any shared beginning of prompts | Extends our 30x saved reading | ✅ partly / `radix_cache` |
| CacheBlend (2024); Prompt Cache, Gim et al. (2023) | Reuse saved reading of pieces in any order | Per-file saved reading | ⏳ `file_cache` |
| KIVI, Liu et al. (2024); KVQuant, Hooper et al. (2024) | Store short-term memory in 2–4 bits | Bigger context in RAM | ⏳ (Kaggle g is our variant) |
| MemGPT, Packer et al. (2023) | AI manages its own long-term memory | Owner-knowledge store | ⏳ `lessons` |
| Mamba, Gu & Dao (2023) | Fixed-size memory instead of growing cache | Needs different models | 🔭 |

## D. Smaller brains, same skill
| Paper (year) | Idea | For Atlas | Status / Sim |
|---|---|---|---|
| GPTQ, Frantar et al. (2022); AWQ, Lin et al. (2023) | 4-bit weights with little loss | We use Q4_K_M | ✅ |
| QuIP#, Tseng et al. (2024); AQLM, Egiazarian et al. (2024) | 2–3 bit with smart codebooks | Lattice tested: smaller but slower on this CPU | ❌ |
| BitNet b1.58, Ma et al. (2024); bitnet.cpp (2024) | Weights only -1, 0, +1: very fast on ordinary CPUs | Only for models trained that way | 🔭 |
| LoRA, Hu et al. (2021); QLoRA, Dettmers et al. (2023); LQER (2024) | Small add-on that fixes errors / adds skills | Kaggle (d) | ⏳ |
| Distillation: MiniLLM (2023); Phi series (2023–24) | Teach a small model from a big one with good data | Later phase | 🔭 |
| SparseGPT (2023); Wanda (2023) | Remove unneeded weights | Not faster on this CPU | ❌ |

## E. Hardware and communication
| Paper (year) | Idea | For Atlas | Status / Sim |
|---|---|---|---|
| Roofline model, Williams et al. (2009) | Speed is limited by memory traffic or by maths, whichever is lower | Basis of our hardware simulator | ✅ |
| LLM in a Flash, Alizadeh et al., Apple (2023) | Load only needed parts from SSD, in big chunks | Bigger models on 16 GB | ⏳ |
| PowerInfer, Song et al. (2023); PowerInfer-2 (2024) | Hot neurons on GPU, cold on CPU | GPU+CPU split not fully explored | 🧪 partly / `hot_cold` |
| DejaVu, Liu et al. (2023) | Predict which neurons are needed, skip the rest | Kaggle f/f2 | 🧪 |
| FlashAttention 1–3, Dao et al. (2022–24) | Fewer memory trips in attention | Already inside llama.cpp | ✅ |
| Mixture-of-Experts: Switch, Fedus et al. (2021); Mixtral (2024); Qwen3-30B-A3B (2025) | Big brain, small active part per word | 30B smart at ~3B cost; tight on 16 GB | ⏳ `moe_30b` |

## F. Systems, routing and economics
| Paper (year) | Idea | For Atlas | Status / Sim |
|---|---|---|---|
| FrugalGPT, Chen et al. (2023) | Cascade: cheap model first, expensive only if needed | Our ladder; up to 98% cost cut reported | ✅ ladder / `escalate_8b` |
| RouteLLM, Ong et al. (2024) | Learn which model should answer | Smarter routing | ⏳ |
| Orca continuous batching, Yu et al. (2022) | Serve many requests together | Background "wide passes" | ⏳ |
| Energy and Policy Considerations, Strubell et al. (2019); "Power Hungry Processing", Luccioni et al. (2023) | Measure AI's energy honestly | Our energy receipt | ✅ |
| Chinchilla, Hoffmann et al. (2022) | Right model size for the data | Background | 📚 |

## G. Our own new ideas (theorized here, in the simulator)
- `speculative_actions`: prepare the next likely step (open the file) while the AI is still writing.
- `certificate`: one honest score per task from checklists + tests + agreement; "verified" only when earned.
- `overnight_study`: when idle, pre-read files and re-practise failed tasks; keep the lessons.
- `skill_compiler`: every result the owner approves becomes a tested Lego block automatically.
- `fact_ledger`: code lists every required fact before writing, ticks them off after.
- `records_by_code`: for data tasks the AI picks the rows; code makes the table and sums.
