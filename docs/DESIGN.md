# Design: model lifecycle for rail-extract

Status: **approved by João on 2026-12-07; built by 2026-12-16.** The plan is in `docs/superpowers/plans/`.

Items marked **[call]** are Claude's proposals. The assumptions about GitHub were tested in step 5;
the results are in section 9.

## 1. Purpose

One claim, proved with tests:

> No model becomes champion unless it is registered with its lineage, scored by the same evaluator,
> and passes a written gate against the current champion. Every decision, including refusals and
> rollbacks, can be traced and rebuilt from a fresh clone.

There are two deliberate exceptions to the gate, both recorded as their own kind of decision: the
bootstrap (there is no champion to compare with) and a rollback (which can only go to a former
champion).

**Goals:** lineage, gate, promotion, rollback, CI evidence, all free and offline-testable.
**Non-goals:** new claims about the models, training, GPU inference, multi-user access, monitoring.
**Would make it a failure:** tuning the gate to get a wanted result, using `test` or `heldout`,
presenting replayed predictions as inference, editing the study.

## 2. Approaches considered

| Question | Chosen | Rejected, and why |
|---|---|---|
| Source of truth | Git files; MLflow is rebuilt from them | Hosted MLflow: CI needs a token, fork PRs get none, history depends on a service. SQLite as a CI artifact: expires, and two runs can overwrite each other |
| Where CI writes decisions | A separate `ledger` branch (João's choice) | Directly on `main`: one history, but `main` could not strictly require PRs |
| Study code and data | Git submodule pinned at `6d505ea` | Pip dependency: the wheel has no `data/` or `predictions/`. Copying files: loses the link to the study |
| Adapter | Verified pointer to Hugging Face | Storing 42 MB per version: a second copy to keep in step, with no gain in traceability |

**Why the ledger branch helps.** `main` can require a PR for every change to code, gate and
candidates. CI's write token is then only useful on the ledger. The cost is that history is in two
places, so every decision names the exact `main` commit it was made from.

## 3. Layout

```
main (PR required)
  registry/candidates/<id>.yaml   one per model version, never edited after merge
  gates/v1.yaml                   the gate; a change is a new file, never an edit   [call]
  examples/candidates/*.yaml      candidates used by the worked example
  third_party/rail-extract-lora   submodule at 6d505ea
  src/lifecycle/                  code and CLI
ledger (orphan branch, written by CI)
  decisions.jsonl                 one line per decision, append-only
```

The brief proposed a single `gate.yaml`. Separate immutable files let an old decision be replayed
under the gate that was in force.

A normal `git clone` fetches both branches, and the code reads `origin/ledger` without checking it
out. In a shallow or single-branch clone the command stops and prints the `git fetch` line to run. It
never treats a missing ledger as an empty one.

## 4. Candidate and lineage

Required for every candidate:

- `id`, `version` (integer, contiguous, so MLflow version numbers are the same on every rebuild)
- `kind`: `regex`, `prompted` or `lora`
- study commit, scorer file hash
- predictions path and SHA-256
- SHA-256 of the validation labels, **passages and split manifest** (the scorer reads all three)

Required by kind:

| Kind | Also required |
|---|---|
| `regex` | hash of `regex_baseline.py` |
| `prompted` | prompt version and hash, constrained decoding on or off, base model and full revision, precision, quantisation |
| `lora` | the same, plus adapter repo, revision, path and SHA-256, training config, seed, training-label hash |

**Evidence level [call].** How we know the predictions came from that adapter:

| Level | Meaning | Candidates |
|---|---|---|
| `stamped` | The prediction run recorded the adapter hash | 4-bit |
| `reproduced` | No hash in the run, but a stamped run gave identical output on all 50 passages | seed 1 |
| `by-name` | Linked only by run name through the study's `freeze.json` | seeds 2 and 3 |

The level is checked: `stamped` needs the hash in the run's record, and `reproduced` must name the
stamped run, whose output is compared. It is shown, not gated on. Inventing a stronger link than the study recorded would be false lineage.

**Registration fails if** a field is missing or unknown, a hash differs, an `id` or `version` is
reused, **a claim differs from what the prediction run recorded** (prompt, base revision, precision,
quantisation), or **re-parsing the raw outputs does not give the stored records**. The last check exists
because the scorer trusts the stored `schema_valid` flag: forging it in memory moved the base model
from 0.92 to 1.00.

**Adapter check.** Offline: the hash must equal the one in the study's `freeze.json`. In CI: the file
is also downloaded at the pinned revision and its bytes are hashed. If the download fails, the check
fails. Base weights are never downloaded or logged.

*Interview version:* "MLflow accepted a made-up model URL and marked it READY. A registry stores what
you tell it, so verification has to happen before registration."

## 5. Evaluation

- The study's `evaluate()` is called unchanged. Champion and candidate are both scored fresh in the
  same run, so they always share a scorer.
- The wrapper accepts `val` only. `test`, `heldout` and `train` are refused before the study's code
  is called, and the wrapper has no way to pass `final=True`.
- The study raises `SystemExit` on errors. The wrapper turns it into a normal error, so CI cannot
  mistake it for a clean exit.

## 6. Gate v1

| Rule | Passes when |
|---|---|
| `f1_gain` | The lower bound of the paired 95% interval on F1 gain is above 0, resampling by passage **and** by section group |
| `fidelity` | Passage fidelity error is at most 0.03 worse than the champion (the study's margin) |
| `schema_valid` | At least 0.95 of outputs are schema-valid |
| `same_data` | Same passage ids, and same label, passage and manifest hashes as the champion |

- The bootstrap is the study's own: 10,000 resamples, seed 20261108.
- All rules always run, and a refusal lists every one that failed.
- Rates are compared as counts out of 50, so rounding cannot flip a decision.

**What step 1 measured:**

| Proposed vs champion | By passage | By section | Expected decision |
|---|---|---|---|
| Base model vs regex | +0.090 [−0.090, +0.240] | [−0.143, +0.270] | Refuse: `f1_gain`, `schema_valid` (0.92) |
| Seed 1 vs regex | +0.282 [+0.202, +0.360] | [+0.194, +0.367] | Pass |
| Seed 3 vs seed 1 | +0.063 [−0.038, +0.151] | [−0.044, +0.182] | Refuse: `f1_gain` |
| 4-bit vs seed 1 | −0.093 [−0.251, +0.037] | [−0.240, +0.067] | Refuse: `f1_gain`, `schema_valid` (0.94) |

**The rules were written after seeing these scores.** The gate demonstrates a process. It is not new
evidence about the models.

**Non-inferiority is not included.** A cheaper model would need a rule such as "lower bound above
−0.10". 4-bit would fail that too (−0.251). With 50 passages the interval is too wide to show that
two models are equivalent, so the rule should wait for more data.

## 7. Decisions

Each line of `decisions.jsonl` holds: `seq`, `kind`, candidate id and file hash, champion before and
after, gate version, rule results, reason, evaluated `main` commit, PR, run URL, approver, time, and
the SHA-256 of the previous line **[call]**.

| Kind | Meaning | Champion moves |
|---|---|---|
| `bootstrap` | First champion; allowed only on an empty ledger | yes |
| `refused` | The gate failed | no |
| `promoted` | The gate passed and João approved | yes |
| `declined` **[call]** | The gate passed and João rejected it | no |
| `rollback` | Moved to a former champion, with a reason | yes |

- A decision records the commit that was *evaluated*. It cannot contain the hash of its own commit.
- The line hashes catch an edited or removed earlier line. They do not stop the repo owner from
  rewriting the whole file, so the ledger branch also blocks force-pushes and deletion.

## 8. Rebuild and verify

- `lifecycle rebuild` creates MLflow runs, versions, tags, metrics and aliases from the two branches.
  If lineage, source or metrics differ, or MLflow has an unknown version, it stops before changing
  anything. Aliases and status tags are reset to what the ledger says.
- `lifecycle check` lists every difference and changes nothing.
- The study's pin can move when a new candidate is added. Models already decided keep the commit they
  were registered at, but all their file hashes, the scorer included, must still match.
- `champion` is the champion after the last decision. `challenger` is the lowest undecided version,
  and is absent when there is none **[call]**.
- "Same state" means the same versions, tags, metrics and aliases. MLflow's random run ids are
  excluded.
- `lifecycle verify` replays each gated decision and compares it with the recorded result.
  It also compares each gate file with its content at the decision's `main` commit: the ledger
  stores measured values, not thresholds, so an edited gate would otherwise replay as recorded.

MLflow is pinned at 3.18.0 with a local SQLite store.

## 9. CI

| Workflow | Trigger | Token | Does |
|---|---|---|---|
| `ci` | PR, push to `main` | read | Lint, tests, secret scan |
| `candidate` | Every PR | read | Check what the PR changes; run the gate on a new candidate and write the job summary; replay the ledger; rebuild MLflow |
| `decide` | Push to `main` with an undecided candidate | read, then write in the final job | Gate again from `main`; record a refusal, or wait for approval and promote |
| `rollback` | Started by hand with target and reason | write, after approval | Verify the target, record the rollback |

1. A refused candidate's PR check is **green**: the check means "evaluated correctly". The summary
   says REFUSED. Otherwise refused models could not be merged and recorded.
2. A candidate PR adds exactly one file under `registry/candidates/` and changes nothing else. Gate or
   code changes need their own PR. It must wait until the candidate before it has been decided, so the
   preview uses the right champion.
3. The PR workflows ask only for a read token, and we do not use `pull_request_target`. PRs from forks
   can never get more. Someone who can already push branches to this repo could add a workflow that
   asks for write access, and write to `ledger`; today that is only João.
4. Promotion runs in a `promotion` environment: João is the required reviewer, only `main` can use it,
   and admin bypass is off.
5. After approval the job reads the ledger again, reruns the gate against the *current* champion,
   tests the rebuild, and then pushes.
6. **Two promotions at once** are stopped by three things: a shared queue (`queue: max`, because the
   default cancels older waiting runs), the check on the expected champion, and git rejecting a push
   that is not a fast-forward. A failed push is never retried without rerunning the gate.
7. A write job stops if the gate, registry, study, scripts or code on `main` changed after the run
   started. A run can wait days for approval, and must not decide under old rules.
8. The write token is given only to the steps that call GitHub, never to the Python code and its
   dependencies.
9. Every review of a run must say the same. GitHub may keep reviews from earlier attempts, so a mix is
   refused and the workflow has to be started again.
10. Actions are pinned by SHA. Text inputs such as the rollback reason reach scripts as environment
   variables, never pasted into shell code.

**Checked in step 5** on a throwaway copy, `cardohso/rail-extract-lifecycle-test`, with the same
rulesets and environment (2026-12-08 to 2026-12-09):
- A token with `contents: write` was refused when it pushed to `main`, force-pushed `ledger` and
  deleted `ledger`. The Actions token added nine decisions to `ledger`, each as `github-actions[bot]`.
- The approver's name is read from the run: decisions 1, 3, 5, 7 and 8 record `cardohso`. Refusals
  record no approver and never wait for one.
- A job that waits for approval holds the `ledger` queue. While one promotion waited, a second
  promotion and a rollback stayed `pending` and did not ask for approval.
- A crash after approval records nothing: `main` changed while the promotion waited, and both
  `promote` and `decline` stopped with "main has changed since this run started".
- A rejection is recorded: decision 9 is `declined`, rejected by `cardohso`.
- From the final test ledger, `verify` replays all nine decisions as recorded and `rebuild` then
  `check` report that MLflow matches git.

Two test-only candidates, copies of seed 1 under new ids, gave the promotions to crash and to reject.
They exist only in the test repo.

**Limit found in that test:** `decline` waits in the same queue. If a rollback were approved between a
rejection and its `decline` job, the champion would have changed, and the decline would be refused as
stale. Nothing wrong is written: the run fails, the candidate stays undecided, and the next `decide`
run asks again.

João starts and approves his own runs, so approval is a deliberate second step, not an independent
review.

## 10. Rollback

`lifecycle rollback --to <id> --reason "..."` refuses an empty reason, a target that was **never
champion**, or a target whose hashes no longer match. Without the second rule, rollback could promote
a refused model without passing the gate. Restoring seed 1 after a rollback uses the same command.

On a laptop the command works on a local ledger file. The real ledger is changed only through the
`rollback` workflow.

## 11. Serving

FastAPI resolves `champion` at startup and returns the model version and `mode` with every answer.

- Regex: `mode: live`, runs on CPU.
- LoRA and base model: `mode: replay`, only for the 50 validation passages, matched by exact heading
  and text. Any other input gets a 503 saying a GPU is needed. There is no silent fallback to regex.
- A saved output that was not schema-valid gets a 502, never an empty list that looks like "no
  requirements".
- `lifecycle serve --mlflow-uri ... --port ...` listens on 127.0.0.1 only. `GET /model` gives the id,
  version, mode and adapter hash.

## 12. Worked example and public history

- `lifecycle demo` runs the six steps of the brief on a temporary ledger and database. It prints
  expected and actual outcomes, and exits with an error if they differ.
- The real ledger contains only CI decisions: regex as bootstrap, the base model refused by PR, seed 1
  promoted by PR.

## 13. Tests

All offline, with small fake adapter files:

- tampered predictions, labels, passages, manifest or adapter; forged `schema_valid`; missing field
- each gate rule refusing on its own
- `test`, `heldout` and `train` refused
- rebuild twice; rebuild from a fresh clone; MLflow changed by hand is detected
- missing ledger branch is an error; edited ledger line is detected
- rollback: no reason, never champion, bad hash, success, restore
- two promotions from the same state: exactly one succeeds
- the regex model run live gives the saved predictions (50 of 50 in step 1)

## 14. Limits to state in the README

- One user, no production traffic, and João approves his own promotions.
- 50 validation passages, also used to tune the models.
- The gate was written after seeing the scores.
- The labels were made by Claude and never checked by a human.
- **Order matters.** Seed 3 passes against regex, so it could become champion if proposed first or
  after a rollback.
- **Repeated tries.** Each new candidate on the same 50 passages raises the chance of a lucky pass.
- Seeds 2 and 3 are linked to their predictions by run name only.
- New candidates need predictions committed in the study and a new submodule pin.

## 15. Left to the builder

Module structure, CLI library, summary wording, test fixtures, and the linter setup (follow the
study: uv, ruff, pytest, Python 3.12).
