# Model Lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A registry where no model becomes champion without verified lineage, the study's scorer and a written gate, with every decision rebuildable from a fresh clone.

**Architecture:** Candidates and gates live on `main`; decisions live on an orphan `ledger` branch written by CI. Pure functions verify, score, gate and append decisions. MLflow is a view rebuilt from both branches.

**Tech Stack:** Python 3.12, uv, pydantic 2, PyYAML, MLflow 3.18.0 (SQLite), FastAPI, httpx, pytest, ruff, GitHub Actions.

**Spec:** `docs/DESIGN.md`

## Global Constraints

- Study submodule `third_party/rail-extract-lora` at `6d505eab30eb520d009d993a83ce8e35d54f5767`; read-only.
- Only split `val` may be scored. `final=True` appears nowhere in `src/`.
- Bootstrap: study code, 10,000 resamples, seed 20261108.
- MLflow aliases `champion` and `challenger`; never stages. Never download or log base weights.
- All tests offline: no GPU, no keys, no network.
- Everything free. No secrets in git. Actions pinned by SHA, default workflow permission `contents: read`.
- ⏸ Ask João before: creating the GitHub repo, pushing, changing repo settings, publishing.
- If a real result differs from the expected one, report it. Never adjust the gate to match.
- CLI uses argparse, like the study. Line length 100, ruff rules `E,F,I,UP,B`.

## Review Focus

1. Plain `git clone` without submodules: the command names `git submodule update --init`, not a hash mismatch. (Task 2)
2. Someone clicks "Re-run" on a finished decision workflow: no second decision is added. (Task 6)
3. Hugging Face is down: registration fails and says "could not verify", which is different from a mismatch. (Task 3)
4. An MLflow database from before the latest decision: rebuild moves the alias and adds no duplicate versions. (Task 7)
5. Two PRs both claim version 4: the second fails with both file names. (Task 2)

## File Structure

| File | Responsibility |
|---|---|
| `src/lifecycle/errors.py` | `LifecycleError` and its subclasses |
| `src/lifecycle/study.py` | Paths and hashes in the pinned study |
| `src/lifecycle/candidate.py` | Candidate schema and loading |
| `src/lifecycle/verify.py` | Hash, re-parse and adapter checks |
| `src/lifecycle/scoring.py` | `val`-only wrapper around the study's scorer |
| `src/lifecycle/gate.py` | Gate file and rules |
| `src/lifecycle/ledger.py` | Decision schema, hash chain, champion state, reading from git |
| `src/lifecycle/decide.py` | Bootstrap, evaluate, promote, refuse, decline, roll back, replay |
| `src/lifecycle/registry.py` | MLflow rebuild and comparison |
| `src/lifecycle/cli.py` | Commands |
| `src/lifecycle/demo.py`, `serve.py` | Worked example, endpoint |

---

## Step 2 of the brief: skeleton (2 h, Sonnet 5.5)

### Task 1: Repo, pinned study, CI

**Files:** Create `pyproject.toml`, `uv.lock`, `.gitmodules`, `.gitignore`, `LICENSE` (MIT), `README.md` (one paragraph), `Makefile`, `src/lifecycle/__init__.py`, `tests/test_setup.py`, `.github/workflows/ci.yml`, `docs/DESIGN.md`, this plan.

- [ ] **Step 1:** Create the local repo in `~/Documents/rail-extract-lifecycle` (proposed name; confirm with João) and add the submodule at the pinned commit.
- [ ] **Step 2:** `pyproject.toml`: `requires-python = ">=3.12,<3.13"`, `mlflow==3.18.0`, `rail-extract` as an editable uv path source to the submodule, dev group pytest and ruff, script `lifecycle = "lifecycle.cli:main"`. `.gitignore` covers `mlflow.db`, `mlruns/`, `mlartifacts/`, `.venv/`.
- [ ] **Step 3:** Write the test:

```python
def test_study_is_pinned_and_importable():
    from rail_extract.labels import ROOT
    assert ROOT.name == "rail-extract-lora"
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    assert head == "6d505eab30eb520d009d993a83ce8e35d54f5767"
```

- [ ] **Step 4:** `uv run pytest -q` → 1 passed.
- [ ] **Step 5:** `Makefile` targets: `setup` (`git submodule update --init` then `uv sync --frozen`), `test`, `demo` (depends on `setup`), `ui`.
- [ ] **Step 6:** `ci.yml` on pull requests and pushes to `main`, `permissions: contents: read`, `submodules: true`, `persist-credentials: false`; jobs `test` (ruff check, ruff format, pytest) and `secrets` (full-history gitleaks). Pins:
  - `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1`
  - `astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2`
  - `gitleaks/gitleaks-action@e0c47f4f8be36e29cdc102c57e68cb5cbf0e8d1e # v3.0.0`
- [ ] **Step 7:** `gitleaks git .` → no leaks. Commit.
- [ ] **Step 8:** ⏸ Ask João, then create the public GitHub repo and push. Expected: CI green.

## Step 3 of the brief: registration and rebuild (4 h, Sonnet 5.5)

### Task 2: Study access and candidate schema

**Files:** Create `errors.py`, `study.py`, `candidate.py`, `examples/candidates/{regex-r0,base-b1,lora-c2-s1,lora-c2-s3,lora-c2-s1-4bit}.yaml`, `registry/candidates/.gitkeep`. Test `tests/conftest.py`, `tests/test_candidate.py`.

**Interfaces — Produces:**
- `errors.py`: `LifecycleError(Exception)`; subclasses `VerificationError`, `UnverifiableError`, `SplitRefused`, `LedgerError`, `StaleChampion`, `DriftError`.
- `study.py`: `sha256_file(path: Path) -> str`; `class Study` with `__init__(root: Path = DEFAULT)`, `commit() -> str`, `data_hashes() -> dict[str, str]` (keys `labels`, `passages`, `manifest`), `scorer_hash() -> str`, `freeze() -> dict`, `predictions_path(system: str) -> Path`.
- `candidate.py`: pydantic models with `extra="forbid"`, discriminated on `kind`: `RegexCandidate`, `PromptedCandidate`, `LoraCandidate`; `Candidate` is their union. `load_candidate(path) -> Candidate`; `load_candidates(directory) -> list[Candidate]` in version order; `candidate_sha(path) -> str`.

`scorer_hash` is the SHA-256 of the concatenated `name:sha256` lines, sorted by name, for the files that can change a score: `evaluate, scoring, numbers, schema, data, labels, splits, candidates, analysis, benchmark`.

Field names:

```yaml
id: lora-c2-s1
version: 3
kind: lora
study_commit: 6d505eab30eb520d009d993a83ce8e35d54f5767
scorer_sha256: <computed>
predictions: {system: L1-C2-s1, sha256: afc139c462efeb860aab9d203727e64ef87fe138aa33a6f8bc8682cfefa634f6}
data: {labels: a4aba57e…, passages: 9b053750…, manifest: 23900cbf…}   # full hashes in the file
prompt: {version: v1, hash: 94db28aaffb2}
constrained: false
base: {model: ibm-granite/granite-4.2-3b, revision: 4e9c275e232f10211ec88644d106a1f6a1b60e06, precision: fp16, quantisation: none}
adapter: {repo: cardohso/granite-rail-extract-lora, revision: 35475698928b438d64c8c6e65c092810bce93fdd, path: C2-s1/adapter_model.safetensors, sha256: a14c3873aa511642c90b4e9b2ae755986f713e885aac91fd7c153d9c00e09489, evidence: reproduced}
training: {config: C2, seed: 1, labels_sha256: c35f080d7e48d00320ae032afa5896bfa836a74964d43dc3ac5fd38803dd9adb}
```

`regex` has `code_sha256` (`73a72a1c…`) instead of `base`, `adapter` and `training`. `prompted` has `base` only. Versions: regex 1, base 2, seed 1 3, seed 3 4, 4-bit 5. Evidence: seed 3 `by-name`, 4-bit `stamped`.

- [ ] **Step 1:** `conftest.py` fixture `study_copy(tmp_path)`: copies the study's `src`, `data`, `results/freeze.json` and the five used `predictions/` folders, and returns a `Study`. Tests tamper only with the copy.
- [ ] **Step 2:** Write failing tests:
  - `test_examples_load`: the five ids in version order 1 to 5.
  - `test_missing_field_fails`: parametrised over every required field of every kind; deleting it raises `VerificationError` naming the field and file.
  - `test_unknown_field_fails`; `test_short_revision_fails` (revisions must match `^[0-9a-f]{40}$`, hashes `^[0-9a-f]{64}$`).
  - `test_duplicate_version_names_both_files`; `test_version_gap_fails`; `test_duplicate_id_fails`.
  - `test_uninitialised_submodule`: `Study(empty_dir)` raises `LifecycleError` containing `git submodule update --init`.
- [ ] **Step 3:** Run, see them fail. Implement. Run → pass. Commit.

### Task 3: Verification

**Files:** Create `verify.py`. Test `tests/test_verify.py`.

**Interfaces — Consumes:** Task 2. **Produces:**
- `AdapterFetcher = Callable[[AdapterRef], Iterator[bytes]]`; `hf_fetcher: AdapterFetcher` streams `https://huggingface.co/{repo}/resolve/{revision}/{path}` with httpx.
- `verify_candidate(c: Candidate, study: Study, fetch: AdapterFetcher | None = None) -> None`: collects every problem, then raises one `VerificationError`.

- [ ] **Step 1:** Write failing tests:
  - `test_all_examples_verify`.
  - `test_tampered_file_fails`: parametrised over predictions, labels, passages, manifest, `scoring.py` and `regex_baseline.py`; append one byte; the error names the file.
  - `test_forged_schema_valid_fails`: set `schema_valid` to true on an invalid B1 record **and** update the candidate's predictions hash; the error says the record does not match its raw output.
  - `test_adapter_hash_must_match_freeze`.
  - `test_adapter_bytes_checked`: a fake fetcher with wrong bytes gives `VerificationError`.
  - `test_fetch_failure_is_unverifiable`: a fetcher raising `httpx.ConnectError` gives `UnverifiableError` containing "could not verify".
  - `test_regex_live_matches_saved`: 50 of 50.
- [ ] **Step 2:** Implement. Re-parse with `rail_extract.scoring.make_prediction(id, system, raw)` and compare whole records. Find the frozen adapter hash in `freeze()["systems"]` by adapter name (`C2-s1`), because the 4-bit benchmark run is not a key there. Also check the prompt hash with `prompts.prompt_hash(version, None)`.
- [ ] **Step 3:** Run → pass. Commit.

### Task 4: Ledger

**Files:** Create `ledger.py`. Test `tests/test_ledger.py`.

**Interfaces — Produces:**
- `class Decision(BaseModel)`: `seq: int`, `kind: Literal["bootstrap","refused","promoted","declined","rollback"]`, `candidate: str`, `candidate_sha256: str`, `champion_before: str | None`, `champion_after: str`, `gate: str | None`, `rules: list[RuleResult]`, `reason: str`, `main_commit: str`, `pr: int | None`, `run_url: str | None`, `approver: str | None`, `time: datetime`, `prev_sha256: str`. `RuleResult`: `rule: str`, `passed: bool`, `detail: str`, `values: dict[str, float]`.
- `class Ledger`: `parse(text: str) -> Ledger`, `decisions`, `champion() -> str | None`, `former_champions() -> set[str]`, `decided() -> set[str]`, `append(d: Decision) -> Ledger`, `dump() -> str`.
- `read_ref(repo: Path, ref: str = "origin/ledger") -> Ledger` using `git show`.

`decided()` holds candidates with a `bootstrap`, `refused`, `promoted` or `declined` line. The first line's `prev_sha256` is 64 zeros.

- [ ] **Step 1:** Write failing tests:
  - `test_round_trip`; `test_champion_follows_decisions` (bootstrap, refused, promoted, rollback).
  - `test_edited_line_detected`, `test_removed_line_detected`: `LedgerError` with the line number.
  - `test_champion_before_must_match`: a line whose `champion_before` is not the current champion is rejected.
  - `test_missing_ref_is_an_error`: in a real temporary repo without the branch, the `LedgerError` contains `git fetch origin ledger:refs/remotes/origin/ledger`. An existing empty file gives an empty ledger.
- [ ] **Step 2:** Implement, run → pass. Commit.

## Step 4 of the brief: gate, promotion, rollback (5 h, **Opus 5.5**)

### Task 5: Scoring and gate

**Files:** Create `scoring.py`, `gate.py`, `gates/v1.yaml`. Test `tests/test_scoring.py`, `tests/test_gate.py`.

**Interfaces — Produces:**
- `scoring.py`: `class Scored` (frozen dataclass): `n: int`, `f1: float`, `fidelity_errors: int`, `schema_valid: int`, `scores: rail_extract.analysis.Scores`, `data: dict[str, str]`. `score(c: Candidate, study: Study, split: str = "val") -> Scored`.
- `gate.py`: `class Gate` with `load(path) -> Gate`; `run_gate(gate: Gate, candidate: Scored, champion: Scored, groups: dict[str, str]) -> list[RuleResult]`, always four results in the file's order.

```yaml
version: v1
written_after_seeing_scores: true
bootstrap: {resamples: 10000, seed: 20261108, units: [passage, group]}
rules:
  f1_gain: {lower_bound_above: 0.0}
  fidelity: {max_increase: 0.03}
  schema_valid: {min_rate: 0.95}
  same_data: {}
```

- [ ] **Step 1:** Write failing scoring tests:
  - `test_reproduces_study_table`: F1 to 3 decimals 0.357, 0.447, 0.639, 0.702, 0.545 for the five examples; fidelity errors 0, 1, 1, 1, 1; schema-valid 50, 46, 48, 49, 47.
  - `test_other_splits_refused`: `test`, `heldout`, `train`, `""`, `"VAL"` raise `SplitRefused`, with `rail_extract.evaluate.evaluate` patched to fail if called.
  - `test_final_never_used`: no `final=` in `src/lifecycle/**/*.py`.
  - `test_study_exit_becomes_error`: a deleted predictions file gives `LifecycleError`, not `SystemExit`.
- [ ] **Step 2:** Implement `score`. Build `Scores` from the result's `passages`, sorted by id, summing `counts` over `rail_extract.scoring.FIELDS`.
- [ ] **Step 3:** Write failing gate tests. Each single-rule test uses synthetic `Scored` values that pass the other three rules:
  - `test_f1_gain_alone_refuses`, `test_fidelity_alone_refuses`, `test_schema_alone_refuses`, `test_same_data_alone_refuses` (one changed hash; also one changed id).
  - `test_group_interval_alone_refuses`: the passage interval is above 0 and the group interval is not.
  - `test_boundaries`, n = 50: one extra fidelity error passes and two fail; 48 schema-valid passes and 47 fails. With n = 100, exactly 3 extra errors and exactly 95 valid pass.
  - `test_lower_bound_of_zero_refuses`: identical systems.
  - `test_all_failures_listed`: base vs regex fails exactly `f1_gain` and `schema_valid`.
  - `test_real_outcomes`: seed 1 vs regex passes; seed 3 vs seed 1 fails only `f1_gain`; 4-bit vs seed 1 fails `f1_gain` and `schema_valid`.
- [ ] **Step 4:** Implement. Use `analysis.resample_indices` and `analysis.compare` once per unit. Compare counts using `Decimal(str(limit)) * n`. If ids differ, `f1_gain` fails with "not comparable" instead of raising.
- [ ] **Step 5:** Run → pass. Commit. If a real outcome differs, stop and tell João.

### Task 6: Decisions

**Files:** Create `decide.py`. Test `tests/test_decide.py`, `tests/test_concurrency.py`.

**Interfaces — Consumes:** Tasks 2 to 5. **Produces:**
- `class Context` (dataclass): `study: Study`, `candidates: dict[str, Candidate]`, `shas: dict[str, str]`, `gates_dir: Path`, `gate: Gate`, `main_commit: str`, `now: Callable[[], datetime]`, `fetch: AdapterFetcher | None`.
- `class Meta` (dataclass): `pr: int | None = None`, `run_url: str | None = None`, `approver: str | None = None`.
- `next_undecided(ctx, ledger) -> str | None`: lowest version.
- `evaluate(ctx, ledger, cid) -> Evaluation` with `verdict: Literal["bootstrap","pass","refuse"]`, `champion: str | None`, `rules: list[RuleResult]`. Writes nothing.
- `bootstrap`, `refuse`, `promote`, `decline`: each `(ctx, ledger, cid, expected_champion: str | None, meta: Meta) -> Ledger`; `decline` also takes `reason: str`.
- `rollback(ctx, ledger, to: str, reason: str, meta: Meta) -> Ledger`.
- `replay(ctx, ledger) -> list[str]`: differences between recorded and recomputed rule results.

- [ ] **Step 1:** Write failing tests:
  - Bootstrap: works on an empty ledger; refused on a non-empty one.
  - `promote` reruns the gate itself and raises if it fails, so a caller cannot skip it. `refuse` raises if the gate passes.
  - `test_stale_champion`: `expected_champion` differs from the ledger → `StaleChampion`.
  - `test_rerun_adds_nothing`: promoting or refusing a decided candidate raises `LedgerError`.
  - `test_tampered_candidate_cannot_be_promoted`.
  - Rollback: empty or blank reason; target never champion (seed 3 after refusal); target already champion; target with a bad hash; success to regex; restore of seed 1.
  - `test_replay_matches`; `test_replay_detects_changed_result` (a ledger with a recomputed hash chain but a false interval).
  - `test_two_promotions_one_wins`: a real temporary bare repo and two clones at the same ledger state; both append and push; exactly one push succeeds. The loser fetches again and gets `StaleChampion`. Use seeds 1 and 3, which both pass against regex.
- [ ] **Step 2:** Implement. `replay` loads the gate named in each decision from `gates_dir` and compares values to 6 decimals.
- [ ] **Step 3:** Run → pass. Commit.

### Task 7: MLflow rebuild

**Files:** Create `registry.py`. Test `tests/test_registry.py`.

**Interfaces — Produces:** `MODEL_NAME = "rail-extract"`; `expected_state(ctx, ledger) -> dict`; `actual_state(uri: str) -> dict`; `rebuild(ctx, ledger, uri: str) -> None`; `check(ctx, ledger, uri: str) -> list[str]`.

State per version: source URI, flattened lineage tags, metrics (`f1`, `fidelity_error`, `schema_valid`), tag `status` (`pending`, `refused`, `declined`, `promoted`, `bootstrap`), tag `decision_seq`. Plus the aliases. Run ids are excluded.

- [ ] **Step 1:** Write failing tests:
  - `test_rebuild_twice_same_state`: also the same number of runs and versions.
  - `test_fresh_clone_same_champion`: clone a temporary repo with both branches, rebuild in each, compare states.
  - `test_old_database_catches_up`: rebuild, add a decision, rebuild; the alias moves and the version count is unchanged.
  - `test_hand_edited_lineage_stops_rebuild`: `DriftError` names the tag. `test_hand_moved_alias_found_by_check`.
  - `test_unknown_version_stops_rebuild`; `test_challenger_absent_when_all_decided`.
  - `test_no_stages_used`: no `stage` API name in `src/`.
- [ ] **Step 2:** Implement with `MlflowClient`. Create versions in order, so MLflow's number equals `version`. Source URIs: `hf://<repo>@<revision>/<path>` for LoRA, `hf://<model>@<revision>` for prompted, `git+https://github.com/cardohso/rail-extract-lora@<commit>#src/rail_extract/regex_baseline.py` for regex. Lineage and source must match or `rebuild` raises; `status`, `decision_seq` and aliases are updated, because git wins.
- [ ] **Step 3:** Run → pass. Commit. ⏸ Show João the gate and the decision code for review.

## Step 5 of the brief: CI promotion (5 h, **Opus 5.5** for permissions, then Sonnet 5.5)

### Task 8: CLI and PR check

**Files:** Create `cli.py`, `.github/workflows/candidate.yml`. Test `tests/test_cli.py`.

**Interfaces — Produces** these commands, all with `--repo` (default `.`) and either `--ledger-ref` (default `origin/ledger`) or `--ledger-file`:

| Command | Does |
|---|---|
| `rebuild`, `check`, `verify` | Task 7 `rebuild` and `check`; `verify` runs `replay` |
| `check-pr --base <sha>` | Finds added candidates, verifies, evaluates, writes Markdown to `$GITHUB_STEP_SUMMARY` |
| `evaluate [--candidate]` | Evaluates one candidate; writes `verdict`, `candidate` and `champion` to `$GITHUB_OUTPUT` |
| `record <bootstrap\|promote\|refuse\|decline>` | Appends to `--ledger-file` only |
| `rollback --to --reason` | Appends to `--ledger-file` only |

`--online` turns on `hf_fetcher`. Exit codes: 0 done (a refusal is 0), 1 lifecycle error, 2 usage.

- [ ] **Step 1:** Write failing tests:
  - `test_refused_candidate_exits_zero`: the summary contains `REFUSED` and each failed rule.
  - `test_tampered_candidate_exits_one`.
  - `test_pr_may_not_edit_a_candidate`; `test_pr_may_not_edit_a_gate`; `test_candidate_pr_may_not_touch_other_files`; `test_pr_without_candidates_passes`.
  - `test_new_candidate_must_name_current_study_commit`.
  - `test_record_refuses_a_git_ref`.
- [ ] **Step 2:** Implement, run → pass.
- [ ] **Step 3:** `candidate.yml`: on every `pull_request` with no path filter, because a required check that never starts would block other PRs. `contents: read`, `fetch-depth: 0`, fetch `ledger`, run `rebuild` and `check-pr --online`. Commit.

### Task 9: Decision and rollback workflows

**Files:** Create `.github/workflows/decide.yml`, `.github/workflows/rollback.yml`, `scripts/push_ledger.sh`. Test `tests/test_workflows.py`.

`decide.yml` (push to `main`, and by hand):

| Job | Runs when | Permissions | Does |
|---|---|---|---|
| `evaluate` | always | `contents: read` | `evaluate --online`; nothing undecided ends the run |
| `refuse` | verdict `refuse` | `contents: write`, `pull-requests: read` | `record refuse`, push |
| `promote` | verdict `pass` or `bootstrap` | the same plus `actions: read`; environment `promotion` | Fetch ledger, `record`, `rebuild`, `check`, push |
| `decline` | `promote` failed | the same as `promote`, no environment | Records `declined` only if the approvals API says `rejected` |

- `rollback.yml`: started by hand, inputs `to` and `reason`, environment `promotion`, the same write steps.
- Write jobs check out `main` with `persist-credentials: false`, and `ledger` separately in `ledger/`. Only that checkout holds the token.
- Concurrency sits on the write jobs: `group: ledger`, `queue: max`, `cancel-in-progress: false`.
- Approver: `GET /repos/{repo}/actions/runs/{run_id}/approvals`, fields `state` and `user.login`. PR: `GET /repos/{repo}/commits/{sha}/pulls`.
- `push_ledger.sh` commits `decisions.jsonl` and pushes once. No retry and no force.

- [ ] **Step 1:** Write failing tests that parse the YAML files:
  - every `uses:` has a 40-character SHA; top-level permissions are `contents: read`; no `pull_request_target`
  - no job in a `pull_request` workflow has a write permission
  - every job that moves the champion has `environment: promotion`
  - no `${{ inputs.` or `${{ github.event.` inside a `run:` block
- [ ] **Step 2:** Implement, run → pass, commit.
- [ ] **Step 3:** ⏸ Ask João, then change settings: create `ledger` with an empty `decisions.jsonl`; ruleset on `main` (PR required, checks `test`, `secrets` and `candidate` required, branch up to date, no force-push or deletion); ruleset on `ledger` (no force-push or deletion); environment `promotion` (João as reviewer, `main` only, admin bypass off, self-review allowed).
- [ ] **Step 4:** Test the design's four **[verify]** items in a **throwaway public test repo**, so the real ledger stays clean. ⏸ Ask first; it must be public, because free accounts have no required reviewers on private repos. Record each result in `DESIGN.md`:
  1. The Actions token can push to `ledger` and is refused on `main`.
  2. A rollback can run while a promotion waits for approval. If not, remove the concurrency group; the champion check and the fast-forward push still protect the ledger.
  3. The approver's name is recorded.
  4. A rejection is recorded as `declined`, and a crash is not.
- [ ] **Step 5:** If item 1 fails, stop and go back to João with options.

## Step 6 of the brief: example and serving (3 h, Sonnet 5.5)

### Task 10: Worked example

**Files:** Create `demo.py`; add `demo` to `cli.py`. Test `tests/test_demo.py`.

- [ ] **Step 1:** Write the failing test: `run_demo(workdir: Path) -> list[Step]` gives kinds `bootstrap, refused, promoted, refused, refused, rollback, rollback` and champions `regex-r0, regex-r0, lora-c2-s1, lora-c2-s1, lora-c2-s1, regex-r0, lora-c2-s1`. The repo's `registry/` and ledger are unchanged.
- [ ] **Step 2:** Implement. It uses `examples/candidates`, a temporary ledger and database, and prints one table with expected and actual. A difference exits 1. A `--keep DIR` option keeps the database for screenshots.
- [ ] **Step 3:** In a new clone, `make demo` → exit 0. Commit.

### Task 11: Serving

**Files:** Create `serve.py`. Test `tests/test_serve.py`.

**Interfaces — Produces:** `create_app(uri: str, study: Study) -> FastAPI`; `POST /extract` with `{heading, text}` → `{requirements, model: {id, version}, mode}`; `GET /model`.

- [ ] **Step 1:** Write failing tests: regex champion gives `mode: live` on new text; LoRA champion gives `mode: replay` on an exact validation passage, with the saved requirements; LoRA champion on other text gives 503 mentioning a GPU and no `requirements` key; a replayed output that was not schema-valid returns 502, not an empty list; no champion stops startup; the version does not change until restart.
- [ ] **Step 2:** Implement, run → pass, commit. This task is the first to cut if time runs short.

## Step 7 of the brief: public evidence (2 h, Sonnet 5.5)

### Task 12: Real decisions

- [ ] **Step 1:** ⏸ PR adding `regex-r0`; João merges and approves. Ledger: `bootstrap`.
- [ ] **Step 2:** ⏸ PR adding `base-b1`. Check green, summary REFUSED. After merge, ledger: `refused`.
- [ ] **Step 3:** ⏸ PR adding `lora-c2-s1`. Summary PASS. João merges, then approves. Ledger: `promoted`.
- [ ] **Step 4:** In a fresh clone: `lifecycle rebuild`, `check` and `verify` → champion `lora-c2-s1`, no differences.

## Step 8 of the brief: documents (3 h, Sonnet 5.5)

### Task 13: README, screenshots, final check

- [ ] **Step 1:** README: 30-second summary, CI badge, Mermaid diagram of the two branches, real `make demo` output, how to add a candidate, how to roll back, and every limit in section 14 of the design. It states near the gate that the rules were written after seeing the scores.
- [ ] **Step 2:** Screenshots of the MLflow UI from the real ledger: versions, aliases, lineage tags.
- [ ] **Step 3:** Update `DESIGN.md` with what step 5 found.
- [ ] **Step 4:** `gitleaks git .` → clean. Fresh clone: `make demo` and `make test` pass.
- [ ] **Step 5:** ⏸ Show João before publishing.
