from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import requests

plt.switch_backend("Agg")


def write_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    return records


def detect_resume_state(
    *,
    output_dir: Path,
    train_log_path: Path,
    eval_log_path: Path,
    no_resume: bool,
) -> tuple[bool, dict | None, list[dict], set[int]]:
    if no_resume:
        return False, None, [], set()

    args_path = output_dir / "args.json"
    if not (args_path.exists() and train_log_path.exists()):
        return False, None, [], set()

    try:
        if train_log_path.stat().st_size == 0:
            return False, None, [], set()
    except Exception:
        pass

    prev_args = None
    try:
        with args_path.open("r", encoding="utf-8") as f:
            prev_args = json.load(f)
    except Exception:
        prev_args = None

    train_log = read_jsonl(train_log_path)
    if not train_log:
        return False, prev_args, [], set()

    evaluated_steps: set[int] = set()
    if eval_log_path.exists():
        for r in read_jsonl(eval_log_path):
            step = r.get("step")
            if isinstance(step, int):
                evaluated_steps.add(step)

    return True, prev_args, train_log, evaluated_steps


def sanitize_report(report: dict | None) -> dict | None:
    if report is None:
        return None
    cleaned = dict(report)
    experiences = cleaned.pop("experiences", None)
    if experiences is not None:
        cleaned["experiences"] = [
            {
                "reward": getattr(exp, "reward", None),
                "conversation": getattr(exp, "conversation", None),
            }
            for exp in experiences
        ]
    return cleaned


def plot_series(
    series: list[dict],
    value_key: str,
    title: str,
    ylabel: str,
    save_path: Path,
    marker: str | None = "s",
    linestyle: str = "-",
    linewidth: int = 2,
    markersize: int = 6,
    color: str = "orange",
    grid: bool = True,
    max_xticks: int = 10,
):
    if not series:
        return
    x_values = [item["progress"] for item in series]
    y_values = [item[value_key] for item in series]
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, marker=marker, linestyle=linestyle,
             linewidth=linewidth, markersize=markersize, color=color, label=value_key)
    plt.xlabel("Training Progress", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.ylim(0, 1)
    if len(x_values) <= max_xticks:
        plt.xticks(x_values)
    plt.legend(fontsize=11)
    if grid:
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[Plot] Saved plot to {save_path}")


def get_remote_env_name(env_server_base: str):
    response = requests.get(f"{env_server_base}/env")
    return response.json()
