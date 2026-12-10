"""The command line contract: evaluate and compare output, and every error path."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.checkpoint import load
from shoplearn.cli import main

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    """Run the program as a stranger would: a new Python process."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=ROOT,
                          capture_output=True, text=True)


@pytest.fixture
def ckpt(tmp_path):
    path = tmp_path / "ckpt.json"
    assert main(["train", "--fee", "100", "--days", "2000", "--seed", "0", "--out", str(path)]) == 0
    return path


def test_evaluate_report(ckpt, capsys):
    assert main(["evaluate", str(ckpt)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["days_trained"] == 2000 and rep["fee"] == 100 and rep["seed"] == 0
    assert rep["optimum"] == pytest.approx(7123.27, abs=0.01)
    assert rep["regret"] == pytest.approx(rep["optimum"] - rep["score"])
    assert len(rep["policy"]) == 11 and all(isinstance(a, int) for a in rep["policy"])
    q = load(ckpt).q
    assert rep["q_sha256"] == hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_compare_output():
    res = run("compare", "--fee", "200", "--days", "300", "--n-seeds", "2")
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["fee"] == 200 and out["days"] == 300 and out["n_seeds"] == 2
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration", "Q-learning"]
    for r in out["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= r.keys()


def _assert_clean_failure(res, out=None):
    assert res.returncode != 0
    assert res.stderr.strip(), "a message must say what is wrong"
    assert "Traceback" not in res.stderr
    if out is not None:
        assert not Path(out).exists(), "--out must not be written on an error"


def _train(out, *extra):
    return run("train", "--fee", "100", "--days", "10", "--seed", "0", "--out", str(out), *extra)


def test_missing_checkpoint(tmp_path):
    _assert_clean_failure(_train(tmp_path / "o.json", "--resume", str(tmp_path / "nope.json")),
                          tmp_path / "o.json")
    _assert_clean_failure(run("evaluate", str(tmp_path / "nope.json")))


@pytest.mark.parametrize("damage", ["truncate", "garbage", "edit", "version", "empty"])
def test_damaged_checkpoint(ckpt, tmp_path, damage):
    text = ckpt.read_text()
    if damage == "truncate":
        ckpt.write_text(text[: len(text) // 2])
    elif damage == "garbage":
        ckpt.write_bytes(b"\x00\xff not json")
    elif damage == "empty":
        ckpt.write_text("")
    else:
        data = json.loads(text)
        if damage == "edit":
            data["q"][0][0] = 123.0  # hand edit: checksum no longer matches
        else:
            data["version"] = 99
        ckpt.write_text(json.dumps(data))
    out = tmp_path / "o.json"
    _assert_clean_failure(_train(out, "--resume", str(ckpt)), out)
    _assert_clean_failure(run("evaluate", str(ckpt)))


@pytest.mark.parametrize("flag,value", [("--fee", "200"), ("--seed", "1"), ("--alpha", "0.3"),
                                        ("--half-life", "inf"), ("--epsilon", "0.1")])
def test_resume_mismatch(ckpt, tmp_path, flag, value):
    out = tmp_path / "o.json"
    given = {"--fee": "100", "--seed": "0", flag: value}  # one setting differs from the file
    args = [x for kv in given.items() for x in kv]
    _assert_clean_failure(run("train", "--days", "5", *args, "--resume", str(ckpt), "--out", str(out)), out)


def test_resume_needs_fee_and_seed(ckpt, tmp_path):
    out = tmp_path / "o.json"
    _assert_clean_failure(run("train", "--days", "5", "--seed", "0", "--resume", str(ckpt),
                              "--out", str(out)), out)


@pytest.mark.parametrize("args", [
    ["--fee", "-1"], ["--fee", "1.5"], ["--days", "0"], ["--seed", "-3"], ["--alpha", "0"],
    ["--alpha", "1.5"], ["--half-life", "0"], ["--half-life", "nan"], ["--epsilon", "-0.1"],
    ["--epsilon", "2"], ["--days", "ten"],
])
def test_argument_out_of_range(tmp_path, args):
    base = {"--fee": "100", "--days": "10", "--seed": "0"}
    base[args[0]] = args[1]
    out = tmp_path / "o.json"
    flat = [x for kv in base.items() for x in kv]
    extra = args if args[0] not in base else []
    _assert_clean_failure(run("train", *flat, *extra, "--out", str(out)), out)


def test_missing_argument_and_too_few_seeds(tmp_path):
    _assert_clean_failure(run("train", "--fee", "0", "--seed", "0", "--out", str(tmp_path / "o")),
                          tmp_path / "o")
    _assert_clean_failure(run("compare", "--fee", "0", "--days", "10", "--n-seeds", "1"))


def test_settings_kept_on_resume_without_flags(ckpt, tmp_path):
    out = tmp_path / "o.json"
    res = run("train", "--fee", "100", "--days", "5", "--seed", "0", "--resume", str(ckpt), "--out", str(out))
    assert res.returncode == 0, res.stderr
    assert load(out).days_trained == 2005


# --- the part that remembers, through the command line ---

def test_cli_resume_same_file_equals_one_go(tmp_path, capsys):
    one, split = tmp_path / "one.json", tmp_path / "split.json"
    assert main(["train", "--fee", "100", "--days", "300", "--seed", "4", "--out", str(one)]) == 0
    assert main(["train", "--fee", "100", "--days", "120", "--seed", "4", "--out", str(split)]) == 0
    assert main(["train", "--fee", "100", "--days", "180", "--seed", "4",
                 "--resume", str(split), "--out", str(split)]) == 0
    capsys.readouterr()
    reports = []
    for path in (one, split):
        assert main(["evaluate", str(path)]) == 0
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0] == reports[1]
    assert reports[0]["days_trained"] == 300


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for p in (a, b):
        main(["train", "--fee", "50", "--days", "400", "--seed", "8", "--out", str(p)])
    assert np.array_equal(load(a).q, load(b).q)
