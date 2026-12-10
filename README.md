# shoplearn — the Lab 07 Q-learner as a program that remembers

Lab 08, LLMs, Agentic AI and Reinforcement Learning, Narxoz University.

`shoplearn` trains the Q-learning agent of Lab 07 on the shop of Lecture 11.1, saves what it has
learned to a checkpoint file, and can continue in a later session exactly where it stopped:
training 5,000 days and then 5,000 more gives the same table, bit for bit, as 10,000 days at once.
It can also evaluate a checkpoint and compare the three routes of Lab 07.

## Install (Python 3.12)

From a fresh clone, in the repository root:

```bash
git clone https://github.com/<you>/<this-repository>.git
cd <this-repository>
python3.12 -m venv .venv          # Windows: py -3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are pinned with `==`. Nothing else needs to be installed:
`python -m shoplearn` works from the repository root.

## Train, continue, evaluate

```bash
# first session: 5,000 days with delivery fee 100, seed 0
python -m shoplearn train --fee 100 --days 5000 --seed 0 --out ckpt.json

# a later session: 5,000 more days from where it stopped (same file in and out is fine)
python -m shoplearn train --fee 100 --days 5000 --seed 0 --resume ckpt.json --out ckpt.json

# how good is the saved policy?
python -m shoplearn evaluate ckpt.json
```

`evaluate` prints one JSON object. For the two sessions above it prints `"days_trained": 10000`,
`"regret": 50.81343360165738`, `"policy": [5, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0]` and
`"q_sha256": "516f7cb5…"`, the same hash as one session of 10,000 days.

Optional training settings: `--alpha` (first step size, default 0.5, in (0, 1]), `--half-life`
(step-size half-life in visits, default 50, `inf` allowed) and `--epsilon` (exploration, default
0.2, in [0, 1]). When resuming, `--fee` and `--seed` must be given and must match the checkpoint;
the other settings are taken from the checkpoint and, if given, must match too.

## Compare the three routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with the optimum and one entry per route (order-up-to sweep, value
iteration, Q-learning), with the seeds 0 … n-seeds−1.

## Errors

A missing or damaged checkpoint, an unsupported checkpoint version, an argument that is missing or
out of range, and a resume whose settings do not match the checkpoint all end with a one-line
message on standard error, a non-zero exit code and no traceback. `--out` is not written then.

## Tests

```bash
python -m pytest -v
```

The tests check my three functions against the supplied checks, that training gives the same table
as `run_q_learning` in `lab08_core.py`, that resuming in several sessions gives the same table as one
session without replaying earlier days, and every error case above. GitHub Actions runs them on
every push (`.github/workflows/tests.yml`).

## Layout

```
lab08_core.py          the supplied shop and harness (unchanged)
shoplearn/learners.py  my three functions from Lab 07
shoplearn/training.py  the training loop, split so that it can stop and continue
shoplearn/checkpoint.py  saving and loading the checkpoint (JSON with a checksum)
shoplearn/cli.py       the command line (train, evaluate, compare)
tests/                 pytest tests
DESIGN.md              design notes and the AI-use declaration
```
