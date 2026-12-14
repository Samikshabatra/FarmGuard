"""Experiment tracking: every run gets a folder with its config, git hash and metrics.

Weights & Biases is optional (``tracking.wandb: true``); the local run folder is always written.
"""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any

import yaml

from farmguard.config import PROJECT_ROOT, resolve


def git_commit() -> str:
    """Current git commit hash, or 'no-git' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


class Run:
    """A tracked run: local folder plus optional W&B mirror."""

    def __init__(self, cfg: dict[str, Any], job: str) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = resolve(cfg, cfg["tracking"]["runs_dir"]) / f"{stamp}_{cfg['experiment']}_{job}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"job": job, "git_commit": git_commit(), "config_path": cfg.get("_path")}
        with (self.dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump({k: v for k, v in cfg.items() if k != "_path"}, f, sort_keys=False)
        self._wandb = None
        if cfg["tracking"].get("wandb"):
            import wandb

            self._wandb = wandb.init(
                project=cfg["tracking"]["wandb_project"],
                name=self.dir.name,
                config=cfg,
                tags=[job],
            )
            self._wandb.config.update({"git_commit": self.meta["git_commit"]})
        self.metrics: dict[str, Any] = {}

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Record metrics (scalars go to W&B; everything goes to metrics.json)."""
        self.metrics.update(metrics)
        if self._wandb is not None:
            scalars = {k: v for k, v in metrics.items() if isinstance(v, int | float)}
            self._wandb.log(scalars, step=step)
        self.save()

    def save(self) -> None:
        """Write meta + metrics to the run folder."""
        with (self.dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump({**self.meta, **self.metrics}, f, indent=2, default=str)

    def finish(self) -> None:
        """Flush and close."""
        self.save()
        if self._wandb is not None:
            self._wandb.finish()
