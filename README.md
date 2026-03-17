# When Experience Helps and Hurts: A Continual Learning View of Memory LLM Agents

<p align="center">
  <img src="assets/CL_Paradigm.png" width="85%" alt="Evaluation protocol: Task A → Task B with shared external memory">
</p>

<p align="center">
  <em>Evaluation protocol for the A→B direction. The agent learns a stream of Task A instances from empty memory, then continues with Task B while reusing the accumulated memory.</em>
</p>

---

## Overview

Memory-augmented LLM agents accumulate experience in external memory rather than updating model weights. Because old experience is preserved and new experience can always be appended, such agents appear to sidestep the stability–plasticity dilemma of parametric continual learning. **We argue that this intuition is incomplete**: the bottleneck shifts to *retrieval*, where old and new memories compete for a finite context window.

This repository provides the code and data for reproducing our two-study investigation:

- **Study 1 — Memory Representation.** How experience is expressed matters: raw trajectories tend to hinder adaptation to new tasks, while abstract insights transfer more safely.
- **Study 2 — Memory Organization.** How experience is stored and retrieved: finer-grained storage granularity and more frequent retrieval can help *or* hurt, depending on the diversity of stored experience and the target task structure.

### Key Findings

> 1. **Abstraction shapes whether memory helps or hurts.** Raw trajectories inject task-specific procedures that displace reasoning under task shift; abstract insights preserve functional guidance.
> 2. **Negative transfer concentrates on hard cases.** Cross-task retrieval disproportionately harms cases the agent cannot yet solve on its own.
> 3. **Finer-grained organization is not universally better.** The design achieving the best forward transfer can simultaneously produce the worst forgetting.
> 4. **A stability–plasticity trade-off emerges through retrieval.** External memory relocates — rather than removes — the continual-learning problem.

### Sample Results

<p align="center">
  <img src="assets/fig_test_milestones_alfworld.png" width="85%" alt="Test performance over training milestones on ALFWorld">
</p>

<p align="center">
  <em>Test success rate on ALFWorld across training milestones. Dashed = from-scratch; Solid = cross-task transfer (A→B). Raw memory suffers from negative transfer on the harder task, while strategy memory maintains more stable performance.</em>
</p>

---

## Memory Designs

We model each memory unit as a key–value pair *(k, v)*, separating **representation** (value) from **organization** (key + retrieval schedule):

| Design | Code `memory_type` | Description |
|---|---|---|
| **Raw** | `raw` | Full action–observation trajectory from each episode |
| **Insight (Cond-Agg)** | `strategy` | LLM-distilled insights, aggregated per task; retrieved once per episode |
| **Cond-Ind** | `strategy_insight` | Individual insight-level entries; each indexed separately, retrieved once per episode |
| **Cond-Step** | `strategy_insight_step` | Same as Cond-Ind but re-queries every *n* execution steps |

<p align="center">
  <img src="assets/Cond_Comparison.png" width="52%" alt="Study 2 memory organization conditions">
</p>

<p align="center">
  <em>Study 2 conditions vary storage granularity and retrieval frequency while holding the information budget (≈3 insights per retrieval) roughly constant.</em>
</p>

---

## Directory Structure

```
.
├── main.py                        # CLI entry point
├── src/                           # Core modules
│   ├── config.py                  #   Environment & task registry
│   ├── data.py                    #   Index loading & normalization
│   ├── memory.py                  #   Memory & task builders
│   ├── metrics.py                 #   CL metric computation
│   ├── io_utils.py                #   I/O, resume, plotting
│   ├── evaluate.py                #   Baseline & eval-only modes
│   └── train.py                   #   Online learning mode
├── scripts/                       # Shell scripts for running experiments
│   ├── exp_config.sh              #   Centralized configuration
│   ├── run_baseline_eval.sh       #   No-memory baseline evaluation
│   ├── run_online.sh              #   Online learning from scratch
│   ├── run_prewarm.sh             #   Online learning with prewarm (transfer)
│   └── run_eval_after.sh          #   Eval-only probe for BWT measurement
├── results/                       # Experiment results (CSV)
│   ├── study1/{alfworld,babyai}/  #   Study 1: Memory Representation
│   └── study2/{alfworld,babyai}/  #   Study 2: Memory Organization
├── indices/                       # Pre-split task indices (train/test)
│   ├── alfworld/
│   └── babyai/
├── assets/                        # Figures
├── AgentGym/                      # Modified AgentGym framework
└── ReMe/                          # ReMe memory server
```

---

## Getting Started

### Prerequisites

1. **Environment servers** — Start ALFWorld and/or BabyAI env servers.
   See `AgentGym/agentenv-alfworld/` and `AgentGym/agentenv-babyai/`.

2. **ReMe memory server** — Start a ReMe instance. See `ReMe/` for setup.

3. **Python dependencies**:
   ```bash
   cd AgentGym/agentenv && pip install -e .
   ```

4. **API key**:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   export OPENAI_API_BASE="https://api.openai.com/v1"
   ```

### Running Modes

| Mode | Flag | Purpose |
|---|---|---|
| **Baseline** | `--run_baseline_eval` | No-memory evaluation; produces `baseline_history.json` |
| **Online** | *(default)* | Online learning with memory from empty |
| **Prewarm** | `--checkpoint_workspace_id` | Online learning initialized from another task's memory |
| **Eval-only** | `--run_eval_only` | Read-only evaluation for backward transfer probes |

All scripts read shared settings from `scripts/exp_config.sh`. Edit that file or override variables inline.

---

## Examples

### Example 1 — Online learning from scratch (raw memory)

```bash
# Step 1: Baseline (no-memory) evaluation on Task A test set
TASK_TEST=./indices/alfworld/taskA_test.json \
OUTPUT_DIR=./runs/alfworld/taskA_baseline \
  bash scripts/run_baseline_eval.sh

# Step 2: Online learning on Task A with raw memory, k=1
MEMORY_TYPE=raw K_RETRIEVAL=1 \
TASK_TRAIN=./indices/alfworld/taskA_train.json \
TASK_TEST=./indices/alfworld/taskA_test.json \
HISTORY_PATH=./runs/alfworld/taskA_baseline/baseline/baseline_history.json \
OUTPUT_DIR=./runs/alfworld/taskA_online_raw_k1 \
  bash scripts/run_online.sh
```

The workspace ID is saved to `./runs/alfworld/taskA_online_raw_k1/args.json` → field `reme_workspace_id`.

### Example 2 — Prewarm (Task A → Task B transfer)

```bash
# Step 1: Baseline on Task B test set
TASK_TEST=./indices/alfworld/taskB_test.json \
OUTPUT_DIR=./runs/alfworld/taskB_baseline \
  bash scripts/run_baseline_eval.sh

# Step 2: Task B learning, initialized from Task A's memory
MEMORY_TYPE=raw K_RETRIEVAL=1 \
TASK_TRAIN=./indices/alfworld/taskB_train.json \
TASK_TEST=./indices/alfworld/taskB_test.json \
HISTORY_PATH=./runs/alfworld/taskB_baseline/baseline/baseline_history.json \
CHECKPOINT_WORKSPACE_ID="<reme_workspace_id from Task A run>" \
OUTPUT_DIR=./runs/alfworld/taskB_prewarm_from_taskA_raw_k1 \
  bash scripts/run_prewarm.sh
```

---

## Continual Learning Metrics

We evaluate using transfer-oriented metrics on held-out test sets:

| Metric | Definition | Interpretation |
|---|---|---|
| **FWT** (Forward Transfer) | Acc(∅→A→B) − Acc(∅→B) | > 0: positive transfer; < 0: impaired plasticity |
| **BWT** (Backward Transfer) | Acc(∅→A→B on A) − Acc(∅→A) | > 0: positive backward transfer; < 0: forgetting |
| **RR** (Retention Rate) | Success rate on baseline-success subset | Measures stability on "easy" cases |
| **NL** (New Learning) | Success rate on baseline-fail subset | Measures plasticity on "hard" cases |

## Output Structure

Each run produces:

```
<output_dir>/
├── args.json                  # Full config + task indices for reproducibility
├── train_log.jsonl            # Per-step training log (reward, success, conversation)
├── eval_log.jsonl             # Milestone evaluations (RR, FT, test performance)
└── metrics/
    ├── stability_series.json
    ├── plasticity_series.json
    ├── cumulative_success_series.json
    └── *.png                  # Auto-generated metric plots
```

---

## Experiment Results

Pre-computed results from the paper are provided as CSV files under `results/`.

```
results/
├── study1/                        # Memory Representation (Raw vs. Insight)
│   ├── alfworld/
│   │   ├── baseline.csv           # No-memory baseline success rates
│   │   ├── single_task.csv        # Single-task training (∅→A, ∅→B)
│   │   ├── a2b_taskA.csv          # BWT: Task A perf after A→B sequence
│   │   ├── a2b_taskB.csv          # FWT: Task B perf after A→B sequence
│   │   ├── b2a_taskA.csv          # FWT: Task A perf after B→A sequence
│   │   └── b2a_taskB.csv          # BWT: Task B perf after B→A sequence
│   └── babyai/                    # (same structure)
└── study2/                        # Memory Organization (Cond-Agg / Cond-Ind / Cond-Step)
    ├── alfworld/                  # (same structure)
    └── babyai/
```

Each CSV contains averaged metrics across runs: `succ` (success rate), `rr` (retention rate), `ft` (forward transfer / new learning rate), and transfer deltas (`d_succ_fwt`, `d_rr`, `d_ft`).

---

## Citation

```bibtex
@inproceedings{anonymous2025experience,
  title     = {When Experience Helps and Hurts: A Continual Learning View of Memory {LLM} Agents},
  author    = {Anonymous},
  year      = {2025},
  note      = {Under review}
}
```

## License

This project is released for research purposes under the MIT License.
