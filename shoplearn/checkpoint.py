"""Saving and loading a ``TrainState`` as a JSON checkpoint.

The file is plain JSON, so it can be read by a person. Floats are written with ``repr``, which
reads back to the same bits, so the table survives a round trip exactly. ``-inf`` (orders that
do not fit) is written as ``null``. A SHA-256 of the content is stored next to it, so a file
that was cut short or edited by hand is refused instead of being trained on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from .training import Settings, TrainState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """The checkpoint is missing, damaged or of a version this program does not read."""


def _digest(body: dict[str, Any]) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_dict(ts: TrainState) -> dict[str, Any]:
    s = ts.settings
    body = {
        "format": FORMAT,
        "version": VERSION,
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": None if math.isinf(s.half_life) else s.half_life,
                     "epsilon": s.epsilon},
        "days_trained": ts.days_trained,
        "q": [[None if math.isinf(x) else float(x) for x in row] for row in ts.q.tolist()],
        "visits": [[int(x) for x in row] for row in ts.visits.tolist()],
        "env": ts.env.get_state(),
        "agent_rng": ts.agent_rng.bit_generator.state,
    }
    return {**body, "sha256": _digest(body)}


def from_dict(data: Any) -> TrainState:
    """Rebuild a ``TrainState``; raise ``CheckpointError`` if anything does not fit."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {data.get('version')!r} is not "
                              f"supported (this program reads version {VERSION})")
    body = {k: v for k, v in data.items() if k != "sha256"}
    if data.get("sha256") != _digest(body):
        raise CheckpointError("checkpoint is damaged (checksum does not match)")
    try:
        st = data["settings"]
        half_life = math.inf if st["half_life"] is None else float(st["half_life"])
        settings = Settings(fee=int(st["fee"]), seed=int(st["seed"]), alpha=float(st["alpha"]),
                            half_life=half_life, epsilon=float(st["epsilon"]))
        mask = legal_mask(settings.params)
        q = np.array([[-np.inf if x is None else float(x) for x in row] for row in data["q"]])
        visits = np.array(data["visits"], dtype=float)
        if q.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError("table has the wrong shape")
        if not (np.isfinite(q[mask]).all() and np.isneginf(q[~mask]).all()):
            raise ValueError("table does not match the orders that fit")
        days = int(data["days_trained"])
        if days < 0 or (visits < 0).any() or visits.sum() != days:
            raise ValueError("day counts are inconsistent")
        env = InventoryEnv(settings.params)
        env.set_state(data["env"])
        rng = np.random.default_rng(0)
        rng.bit_generator.state = data["agent_rng"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc})") from exc
    return TrainState(settings, days, q, visits, env, rng)


def load(path: str | os.PathLike[str]) -> TrainState:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {p}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {p}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint is damaged (not complete JSON): {p}") from None
    return from_dict(data)


def save(ts: TrainState, path: str | os.PathLike[str]) -> None:
    """Write atomically: a crash never leaves a half-written checkpoint behind."""
    p = Path(path)
    text = json.dumps(to_dict(ts), allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=p.parent if str(p.parent) else ".", prefix=".ckpt-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)  # mkstemp makes it private; a checkpoint is a normal file
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
