# rail-extract-lifecycle

[![ci](https://github.com/cardohso/rail-extract-lifecycle/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cardohso/rail-extract-lifecycle/actions/workflows/ci.yml)

A model lifecycle for the extraction models in
[rail-extract-lora](https://github.com/cardohso/rail-extract-lora): register, evaluate, promote and
roll back, with git as the source of truth and MLflow as a view rebuilt from it.

## In 30 seconds

> No model becomes champion unless it is registered with its lineage, scored by the same evaluator,
> and passes a written gate against the current champion. Every decision, including refusals and
> rollbacks, can be traced and rebuilt from a fresh clone.

- **A candidate is a YAML file** in a pull request: model kind, adapter repo, revision and SHA-256,
  the study commit, and the hashes of the predictions, labels, passages and scorer. CI checks every
  hash before anything is scored.
- **The gate is a file** (`gates/v1.yaml`). After a merge, CI scores the candidate and the champion
  with the study's own scorer on the validation split, and runs a paired bootstrap.
- **A refusal is recorded at once. A promotion waits** for João's approval in a GitHub environment.
- **Decisions go to an append-only, hash-chained ledger** on its own branch, written only by CI.
- **MLflow is rebuilt from git.** Aliases `champion` and `challenger`; no stages. Delete the database
  and `lifecycle rebuild` gives the same state back.

```bash
git clone https://github.com/cardohso/rail-extract-lifecycle && cd rail-extract-lifecycle
make demo    # the worked example, on its own ledger and database; needs uv
```

## How it fits together

```mermaid
flowchart LR
    subgraph main["main (pull requests only)"]
        C["registry/candidates/*.yaml"]
        G["gates/v1.yaml"]
        S["third_party/rail-extract-lora<br/>(submodule, pinned)"]
    end
    subgraph ledger["ledger (written only by CI)"]
        L["decisions.jsonl<br/>append-only, hash-chained"]
    end
    PR["Pull request<br/>adds one candidate"] -->|"candidate check:<br/>hashes, gate preview"| C
    C -->|"decide: verify, score,<br/>run the gate"| D{Gate}
    G --> D
    S --> D
    D -->|fails| R["refused"] --> L
    D -->|passes| A{"João approves?<br/>(environment: promotion)"}
    A -->|yes| P["promoted"] --> L
    A -->|no| N["declined"] --> L
    RB["rollback workflow<br/>target + reason, approved"] --> L
    main --> M[("MLflow<br/>rebuilt view")]
    L --> M
```

Why two branches: `main` requires a pull request for every change to code, gates and candidates, so
CI's write token is only useful on `ledger`. Each decision names the exact `main` commit it was made
from. Details and the alternatives considered are in [docs/DESIGN.md](docs/DESIGN.md).

## What MLflow does here, and what it doesn't

MLflow holds the model versions, their lineage tags and the `champion` alias. `lifecycle serve` reads
that alias to choose the model.

It doesn't decide anything. Any client that can write to the MLflow database can move `champion` with
one call, and nothing there ties the move to a gate result or an approval. So the authority is git:
the candidates and the gate on `main`, and the decisions on `ledger`. MLflow is a view of them.
`lifecycle check` lists any difference between the two, and `lifecycle rebuild` recreates MLflow from
git.

## The current champion, traced

The real ledger, written by `github-actions[bot]`:

| # | Decision | Candidate | Champion after | Reason | PR | Approver | Run |
|---|---|---|---|---|---|---|---|
| 1 | bootstrap | `regex-r0` | `regex-r0` | first champion; there was no model to compare with | [#5](https://github.com/cardohso/rail-extract-lifecycle/pull/5) | cardohso | [run](https://github.com/cardohso/rail-extract-lifecycle/actions/runs/48404707572) |
| 2 | refused | `base-b1` | `regex-r0` | failed: f1_gain, schema_valid | [#6](https://github.com/cardohso/rail-extract-lifecycle/pull/6) | — | [run](https://github.com/cardohso/rail-extract-lifecycle/actions/runs/48987450714) |
| 3 | promoted | `lora-c2-s1` | `lora-c2-s1` | passed every rule of gate v1 | [#7](https://github.com/cardohso/rail-extract-lifecycle/pull/7) | cardohso | [run](https://github.com/cardohso/rail-extract-lifecycle/actions/runs/49781501232) |

The champion is MLflow version 3, `lora-c2-s1`: adapter `cardohso/granite-rail-extract-lora` at
revision `35475698…`, file SHA-256 `a14c3873…`, validation labels `a4aba57e…`. From a fresh clone,
after `make setup` (it checks out the study submodule; `uv run` fails without it):

```text
$ uv run lifecycle verify
replayed 3 decisions: all as recorded
$ uv run lifecycle rebuild
rebuilt sqlite:///mlflow.db
$ uv run lifecycle check
MLflow matches git
```

The MLflow UI after that rebuild: three versions, the `champion` alias, and each version's status.

![MLflow versions, aliases and status](docs/img/mlflow-versions.png)

Lineage tags on the champion. The adapter:

![Adapter revision and SHA-256 on version 3](docs/img/mlflow-lineage-adapter.png)

The candidate file and the data it was scored on:

![Candidate and data hashes on version 3](docs/img/mlflow-lineage-data.png)

## Worked example

`make demo` runs every way the champion can change, on a temporary ledger and database. It exits 1 if
any step differs from what is expected. Real output:

| Step | Expected | Actual | Champion after | | Reason |
|---|---|---|---|---|---|
| add regex-r0 | bootstrap | bootstrap | regex-r0 | ok | first champion; there was no model to compare with |
| add base-b1 | refused | refused | regex-r0 | ok | failed: f1_gain, schema_valid |
| add lora-c2-s1 | promoted | promoted | lora-c2-s1 | ok | passed every rule of gate v1 |
| add lora-c2-s3 | refused | refused | lora-c2-s1 | ok | failed: f1_gain |
| add lora-c2-s1-4bit | refused | refused | lora-c2-s1 | ok | failed: f1_gain, schema_valid |
| roll back to regex-r0 | rollback | rollback | regex-r0 | ok | demo: suppose seed 1 gave wrong answers in use; return to the regex baseline while it is checked |
| restore lora-c2-s1 | rollback | rollback | lora-c2-s1 | ok | demo: the check cleared seed 1; restore it |

`all 7 steps as expected`. Add `--keep DIR` to keep the database and open it in the MLflow UI.

## Try to break it

Three edits that should not go unnoticed. All of them stay on your machine. Start from a fresh clone:

```bash
git clone https://github.com/cardohso/rail-extract-lifecycle
cd rail-extract-lifecycle
make setup
uv run lifecycle rebuild
```

**1. Loosen the gate after a decision.**

```bash
perl -pi -e 's/max_increase: 0.03/max_increase: 0.05/' gates/v1.yaml
uv run lifecycle verify         # error: gates/v1.yaml has changed since commit ...
git checkout gates/v1.yaml      # undo
```

**2. Rewrite a past decision.** This turns the refusal on line 2 into a pass, in a copy of the ledger.
Each line carries the hash of the line before it, so line 3 no longer fits.

```bash
git show origin/ledger:decisions.jsonl > edited.jsonl
perl -pi -e 's/failed: f1_gain, schema_valid/passed every rule/ if $. == 2' edited.jsonl
uv run lifecycle verify --ledger-file edited.jsonl    # error: line 3: does not follow from line 2
rm edited.jsonl                                       # undo
```

**3. Move the champion in MLflow, without a decision.**

```bash
uv run python -c "import mlflow; mlflow.MlflowClient('sqlite:///mlflow.db').set_registered_model_alias('rail-extract', 'champion', '1')"
uv run lifecycle check          # error: alias champion: git says 3, MLflow says 1
uv run lifecycle rebuild        # undo: MLflow is recreated from git
uv run lifecycle check          # MLflow matches git
```

To see the versions in a browser, run the command below and open <http://127.0.0.1:5055>. Choose
**Model training** at the top of the sidebar (the default, GenAI, hides the model registry), then
**Model registry**, then `rail-extract`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5055
```

## The gate

**The rules were written after seeing the validation scores.** The gate demonstrates a process; it is
not new evidence about the models.

| Rule | Passes when |
|---|---|
| `f1_gain` | The lower bound of the paired 95% interval on F1 gain is above 0, resampling by passage **and** by section group (10,000 resamples, seed 20261108, the study's own bootstrap) |
| `fidelity` | Passages with a number that is not in the text: at most 0.03 worse than the champion |
| `schema_valid` | At least 0.95 of outputs are schema-valid |
| `same_data` | Same passage ids as the champion. Both are scored on the same files of the pinned study; that each candidate's recorded data hashes match those files is checked when it is registered |

Only the `val` split can be scored; the code refuses `test` and `heldout`. If a real result differs
from what was expected, it is reported, and the gate is not changed to match. A new gate is a new
file, so old decisions can still be replayed under the gate that was in force. `lifecycle verify`
also compares each gate with its content at the commit a decision was made from, so an edited gate
is detected.

## Adding a candidate

1. The predictions must already be committed in the study, and the submodule pin must include them.
2. Copy a file from `examples/candidates/` to `registry/candidates/<id>.yaml`. Give it the next
   version number (no gaps) and fill in every hash. Check it locally:
   `uv run lifecycle evaluate --candidate <id> --online`.
3. Open a pull request that adds that one file and nothing else. The `candidate` check verifies the
   hashes, downloads the adapter and hashes its bytes, and writes a gate preview to the job summary.
   A refused candidate's check is still green: it means "evaluated correctly".
4. Merge. `decide` runs the gate again from `main`. A refusal is recorded at once. A pass waits for
   approval: Actions, the `decide` run, **Review deployments**, `promotion`. Approve to promote,
   reject to record `declined`.

One candidate at a time: a new one cannot be added while an earlier one is undecided.

## Rolling back

Actions → `rollback` → **Run workflow**, with the target and a reason. After approval, the champion
moves back. The target must have been champion before and its files must still match. The gate is
not run, because the target passed it, or was the bootstrap. Restoring the newer model later uses the
same workflow.

## Serving

```bash
uv run lifecycle serve --port 8000    # 127.0.0.1 only
```

It reads the champion from MLflow once, at startup. `GET /model` gives the id, version, mode and
adapter hash. `POST /extract` with `{heading, text}` answers with the requirements, the model and a
`mode`:

- `live`: the regex model, on any text, on a CPU.
- `replay`: trained models need a GPU, so they only replay their saved outputs for the 50 validation
  passages, matched by exact heading and text. Any other text gets a 503 saying a GPU is needed.
  There is no silent fallback to regex.

## Limits

- One user, no production traffic, and João approves his own promotions, so approval is a deliberate
  second step, not an independent review.
- 50 validation passages, which were also used to tune the models.
- The gate was written after seeing the scores.
- The labels were made by Claude and never checked by a human.
- **Order matters.** Seed 3 passes against regex, so it could become champion if it were proposed
  first or after a rollback.
- **Repeated tries.** Each new candidate on the same 50 passages raises the chance of a lucky pass.
- Seeds 2 and 3 are linked to their predictions by run name only. Seed 1's link was reproduced, and
  4-bit's was stamped by its run.
- New candidates need predictions committed in the study and a new submodule pin.
- A decision waiting for approval holds the single queue, so a forgotten approval blocks every later
  decision. If a rollback were approved between a rejection and its `decline` job, the rejection
  would not be recorded, and the next `decide` run would ask again.
- Anyone who can push branches to this repo could add a workflow that writes to `ledger`. Today that
  is only João.

## Development

Needs [uv](https://docs.astral.sh/uv/). `make setup`, `make test` (all offline: no GPU, no keys, no
network) and `make lint`. Python 3.12, MLflow 3.18.0 with SQLite. The design, with every decision and
the alternatives, is in [docs/DESIGN.md](docs/DESIGN.md).

Code under the [MIT licence](LICENSE). The study, its data and the adapter keep their own licences.
