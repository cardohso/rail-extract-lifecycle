import pytest
import yaml

from conftest import EXAMPLES
from lifecycle import decide
from lifecycle.decide import Meta
from lifecycle.errors import LedgerError, LifecycleError, StaleChampion, VerificationError
from lifecycle.ledger import Ledger
from lifecycle.study import sha256_file

REGEX, BASE, SEED1, SEED3 = "regex-r0", "base-b1", "lora-c2-s1", "lora-c2-s3"
FOUR_BIT = "lora-c2-s1-4bit"
EMPTY = Ledger()
META = Meta(pr=7, run_url="https://example.invalid/run/1", approver="someone")


@pytest.fixture
def ctx(context):
    return context()


@pytest.fixture
def started(ctx):
    """Regex is champion."""
    return decide.bootstrap(ctx, EMPTY, REGEX, None, META)


@pytest.fixture
def promoted(ctx, started):
    """Seed 1 is champion, the base model was refused."""
    ledger = decide.refuse(ctx, started, BASE, REGEX, META)
    return decide.promote(ctx, ledger, SEED1, REGEX, META)


def tamper(study, file):
    with (study.root / file).open("ab") as f:
        f.write(b"\n")


# ------------------------------------------------------------------ bootstrap and evaluation


def test_bootstrap_on_an_empty_ledger(started):
    d = started.decisions[0]
    assert (d.kind, d.champion_before, d.champion_after) == ("bootstrap", None, REGEX)
    assert (d.gate, d.rules) == (None, [])
    assert (d.pr, d.run_url, d.approver) == (7, META.run_url, "someone")


@pytest.mark.parametrize("expected", [None, REGEX])
def test_bootstrap_refused_on_a_non_empty_ledger(ctx, started, expected):
    with pytest.raises(LifecycleError):
        decide.bootstrap(ctx, started, SEED1, expected, META)


def test_only_bootstrap_works_on_an_empty_ledger(ctx):
    for action in (decide.promote, decide.refuse):
        with pytest.raises(LifecycleError):
            action(ctx, EMPTY, SEED1, None, META)


def test_next_undecided_is_the_lowest_version(ctx, started, promoted):
    assert decide.next_undecided(ctx, EMPTY) == REGEX
    assert decide.next_undecided(ctx, started) == BASE
    assert decide.next_undecided(ctx, promoted) == SEED3


def test_next_undecided_is_none_when_all_are_decided(ctx, promoted):
    ledger = decide.refuse(ctx, promoted, SEED3, SEED1, META)
    ledger = decide.refuse(ctx, ledger, FOUR_BIT, SEED1, META)
    assert decide.next_undecided(ctx, ledger) is None


def test_evaluate_verdicts(ctx, started):
    assert decide.evaluate(ctx, EMPTY, REGEX).verdict == "bootstrap"
    assert decide.evaluate(ctx, started, BASE).verdict == "refuse"
    result = decide.evaluate(ctx, started, SEED1)
    assert (result.verdict, result.champion, len(result.rules)) == ("pass", REGEX, 4)


def test_unknown_candidate(ctx, started):
    with pytest.raises(LifecycleError, match="nobody"):
        decide.evaluate(ctx, started, "nobody")


# ------------------------------------------------------------------ promote, refuse, decline


def test_promotion_records_what_it_was_based_on(ctx, promoted):
    d = promoted.decisions[-1]
    assert (d.kind, d.champion_before, d.champion_after) == ("promoted", REGEX, SEED1)
    assert (d.gate, d.main_commit, d.candidate_sha256) == ("v1", "b" * 40, ctx.shas[SEED1])
    assert all(r.passed for r in d.rules)


def test_refusal_names_every_failed_rule(promoted):
    d = promoted.decisions[1]
    assert (d.kind, d.champion_after) == ("refused", REGEX)
    assert "f1_gain" in d.reason
    assert "schema_valid" in d.reason
    assert "fidelity" not in d.reason


def test_promote_reruns_the_gate(ctx, started):
    with pytest.raises(LifecycleError, match="refuse"):
        decide.promote(ctx, started, BASE, REGEX, META)


def test_refuse_needs_a_failed_gate(ctx, started):
    with pytest.raises(LifecycleError, match="pass"):
        decide.refuse(ctx, started, SEED1, REGEX, META)


def test_decline_keeps_the_champion(ctx, started):
    ledger = decide.decline(ctx, started, SEED1, REGEX, META, reason="too slow")
    d = ledger.decisions[-1]
    assert (d.kind, d.reason, ledger.champion()) == ("declined", "too slow", REGEX)


def test_decline_needs_a_passed_gate_and_a_reason(ctx, started):
    with pytest.raises(LifecycleError, match="refuse"):
        decide.decline(ctx, started, BASE, REGEX, META, reason="no")
    with pytest.raises(LifecycleError, match="reason"):
        decide.decline(ctx, started, SEED1, REGEX, META, reason=" ")


def test_stale_champion(ctx, promoted):
    """Seed 3 was evaluated against regex, but seed 1 was promoted in the meantime."""
    with pytest.raises(StaleChampion, match=SEED1):
        decide.promote(ctx, promoted, SEED3, REGEX, META)


@pytest.mark.parametrize("expected", [REGEX, SEED1])
def test_rerun_adds_nothing(ctx, promoted, expected):
    with pytest.raises(LedgerError, match="already decided"):
        decide.promote(ctx, promoted, SEED1, expected, META)
    with pytest.raises(LedgerError, match="already decided"):
        decide.refuse(ctx, promoted, BASE, expected, META)


def test_tampered_candidate_cannot_be_promoted(context, study_copy, started):
    ctx = context(study=study_copy)
    tamper(study_copy, "predictions/L1-C2-s1/val.jsonl")
    with pytest.raises(VerificationError, match="L1-C2-s1"):
        decide.promote(ctx, started, SEED1, REGEX, META)


def test_tampered_champion_stops_the_comparison(context, study_copy, started):
    ctx = context(study=study_copy)
    tamper(study_copy, "predictions/R0/val.jsonl")
    with pytest.raises(VerificationError, match=REGEX):
        decide.promote(ctx, started, SEED1, REGEX, META)


def test_wrong_adapter_bytes_cannot_be_promoted(context, started):
    with pytest.raises(VerificationError, match="downloaded"):
        decide.promote(context(fetch=lambda a: iter([b"x"])), started, SEED1, REGEX, META)


def test_champion_file_changed_after_its_decision(context, ctx, started):
    changed = context(shas=ctx.shas | {REGEX: "0" * 64})
    with pytest.raises(VerificationError, match="changed after"):
        decide.evaluate(changed, started, SEED1)


def test_champion_may_name_an_older_study_commit(context, candidate_dir):
    """A new candidate needs a new study pin. Older models keep the commit they were registered at;
    their files are still checked by hash."""
    file = candidate_dir / f"{REGEX}.yaml"
    file.write_text(yaml.safe_dump(yaml.safe_load(file.read_text()) | {"study_commit": "0" * 40}))
    ctx = context(candidate_dir)
    with pytest.raises(VerificationError, match="study_commit"):
        decide.bootstrap(ctx, EMPTY, REGEX, None, META)
    ledger = decide.bootstrap(context(), EMPTY, REGEX, None, META)
    old = ledger.decisions[0].model_copy(update={"candidate_sha256": sha256_file(file)})
    assert decide.evaluate(ctx, EMPTY.append(old), SEED1).verdict == "pass"


# ------------------------------------------------------------------ rollback


def test_rollback_and_restore(ctx, promoted):
    ledger = decide.rollback(ctx, promoted, REGEX, "seed 1 is too slow", META)
    d = ledger.decisions[-1]
    assert (d.kind, d.reason, ledger.champion()) == ("rollback", "seed 1 is too slow", REGEX)
    assert (d.gate, d.rules) == (None, [])
    assert decide.rollback(ctx, ledger, SEED1, "fixed", META).champion() == SEED1


@pytest.mark.parametrize("reason", ["", "  \n"])
def test_rollback_needs_a_reason(ctx, promoted, reason):
    with pytest.raises(LedgerError, match="reason"):
        decide.rollback(ctx, promoted, REGEX, reason, META)


def test_rollback_to_a_model_that_was_never_champion(ctx, promoted):
    ledger = decide.refuse(ctx, promoted, SEED3, SEED1, META)
    for target in (SEED3, BASE, FOUR_BIT):
        with pytest.raises(LedgerError, match="not a former champion"):
            decide.rollback(ctx, ledger, target, "why not", META)


def test_rollback_to_the_current_champion(ctx, promoted):
    with pytest.raises(LedgerError, match="not a former champion"):
        decide.rollback(ctx, promoted, SEED1, "again", META)


def test_rollback_to_a_tampered_model(context, study_copy, promoted):
    tamper(study_copy, "src/rail_extract/regex_baseline.py")
    with pytest.raises(VerificationError, match="regex_baseline.py"):
        decide.rollback(context(study=study_copy), promoted, REGEX, "reason", META)


def test_rollback_to_a_changed_candidate_file(context, ctx, promoted):
    changed = context(shas=ctx.shas | {REGEX: "0" * 64})
    with pytest.raises(VerificationError, match="changed after"):
        decide.rollback(changed, promoted, REGEX, "reason", META)


def test_rollback_on_an_empty_ledger(ctx):
    with pytest.raises(LedgerError):
        decide.rollback(ctx, EMPTY, REGEX, "reason", META)


# ------------------------------------------------------------------ replay


def rewrite(ledger, index, **fields):
    """A forged ledger: one decision changed and every later hash recomputed."""
    out = Ledger()
    for i, d in enumerate(ledger.decisions):
        update = {"prev_sha256": out.head_sha256()} | (fields if i == index else {})
        out = out.append(d.model_copy(update=update))
    return Ledger.parse(out.dump())


def test_replay_matches(ctx, promoted):
    ledger = decide.rollback(ctx, promoted, REGEX, "reason", META)
    assert decide.replay(ctx, ledger) == []
    assert decide.replay(ctx, Ledger.parse(ledger.dump())) == []


def test_replay_detects_changed_value(ctx, promoted):
    rules = list(promoted.decisions[2].rules)
    values = rules[0].values | {"passage_low": 0.4}
    rules[0] = rules[0].model_copy(update={"values": values})
    differences = decide.replay(ctx, rewrite(promoted, 2, rules=rules))
    assert len(differences) == 1
    assert "decision 3" in differences[0]
    assert "f1_gain" in differences[0]


def test_replay_detects_a_refused_model_recorded_as_promoted(ctx, started):
    """The forger also marks every rule as passed, or removes the rules."""
    refused = decide.refuse(ctx, started, BASE, REGEX, META).decisions[1]
    passed = [r.model_copy(update={"passed": True}) for r in refused.rules]
    for rules in (refused.rules, passed, []):
        update = {"kind": "promoted", "champion_after": BASE, "rules": rules}
        forged = started.append(refused.model_copy(update=update))
        assert any("decision 2" in x for x in decide.replay(ctx, forged))


def test_replay_detects_a_promotion_without_a_gate(ctx, promoted):
    differences = decide.replay(ctx, rewrite(promoted, 2, gate=None, rules=[]))
    assert differences == [f"decision 3 (promoted {SEED1}): has no gate"]


def test_replay_detects_a_changed_candidate_file(context, ctx, promoted):
    changed = context(shas=ctx.shas | {BASE: "0" * 64})
    assert any(BASE in x for x in decide.replay(changed, promoted))


def test_replay_uses_the_gate_named_in_the_decision(context, started, promoted, tmp_path):
    """Today's gate may be stricter; old decisions are judged by the gate they used."""
    data = yaml.safe_load((EXAMPLES.parents[1] / "gates/v1.yaml").read_text()) | {"version": "v2"}
    data["rules"]["schema_valid"]["min_rate"] = 1.0
    (tmp_path / "v2.yaml").write_text(yaml.safe_dump(data))
    strict = context(gate=decide.Gate.load(tmp_path / "v2.yaml"))
    assert decide.evaluate(strict, started, SEED1).verdict == "refuse"
    assert decide.replay(strict, promoted) == []
