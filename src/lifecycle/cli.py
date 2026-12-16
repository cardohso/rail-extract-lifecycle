"""The `lifecycle` command.

Exit codes: 0 done (a refused model is a normal result), 1 something is wrong, 2 wrong usage.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from lifecycle import decide
from lifecycle.candidate import candidate_sha, load_candidates
from lifecycle.decide import Context, Evaluation, Meta
from lifecycle.errors import DriftError, LedgerError, LifecycleError, VerificationError
from lifecycle.gate import Gate
from lifecycle.ledger import Ledger, read_ref
from lifecycle.study import Study
from lifecycle.verify import hf_fetcher

CANDIDATES = "registry/candidates/"
GATES = "gates/"
HEADLINES = {
    "bootstrap": "BOOTSTRAP: there is no champion yet, so there is nothing to compare with",
    "pass": "PASSED the gate",
    "refuse": "REFUSED by the gate",
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except LifecycleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", type=Path, default=Path("."), help="a checkout of main")
    common.add_argument(
        "--online", action="store_true", help="also download each adapter and hash it"
    )
    reads = argparse.ArgumentParser(add_help=False)
    source = reads.add_mutually_exclusive_group()
    source.add_argument("--ledger-ref", default="origin/ledger", help="default: origin/ledger")
    source.add_argument("--ledger-file", type=Path)
    # Writing goes to a file only. What git accepts afterwards is decided by the push.
    writes = argparse.ArgumentParser(add_help=False)
    writes.add_argument("--ledger-file", type=Path, required=True)
    writes.add_argument("--pr", type=int)
    writes.add_argument("--run-url")
    writes.add_argument("--reviews", type=Path, help="the run's approvals, as GitHub returns them")
    mlflow = argparse.ArgumentParser(add_help=False)
    mlflow.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")

    parser = argparse.ArgumentParser(prog="lifecycle", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name: str, run, text: str, *parents) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=text, description=text, parents=[common, *parents])
        p.set_defaults(run=run)
        return p

    add("rebuild", _rebuild, "bring MLflow to the state git describes", reads, mlflow)
    add("check", _check, "list the differences between git and MLflow", reads, mlflow)
    add("verify", _verify, "replay every decision in the ledger", reads)
    p = add("check-pr", _check_pr, "check what a pull request changes", reads)
    p.add_argument("--base", required=True, help="the commit the pull request would be merged into")
    p = add("evaluate", _evaluate, "run the gate on one candidate; changes nothing", reads)
    p.add_argument("--candidate", help="default: the next undecided one")
    p = add("record", _record, "append a decision to a ledger file", writes)
    p.add_argument("kind", choices=["bootstrap", "promote", "refuse", "decline"])
    p.add_argument("--candidate", required=True)
    p.add_argument("--expected-champion", required=True, help="empty when there is none")
    p = add("rollback", _rollback, "return to a former champion, in a ledger file", writes)
    p.add_argument("--to", required=True)
    p.add_argument("--reason", required=True)
    p = add("serve", _serve, "answer with the champion over HTTP, on this machine only", mlflow)
    p.add_argument("--port", type=int, default=8000)
    p = add("demo", _demo, "run the worked example on its own ledger and database")
    p.add_argument("--keep", type=Path, help="keep the ledger and MLflow database in this folder")
    return parser


# ------------------------------------------------------------------ what the commands work on


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode:
        raise LifecycleError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def _context(args: argparse.Namespace) -> Context:
    return build_context(args.repo, args.repo / CANDIDATES, args.online)


def build_context(repo: Path, directory: Path, online: bool = False) -> Context:
    """Decide from the candidates in `directory`, with the gate and study of `repo`."""
    candidates = load_candidates(directory)
    return Context(
        study=Study(repo / "third_party/rail-extract-lora"),
        candidates={c.id: c for c in candidates},
        shas={c.id: candidate_sha(directory / f"{c.id}.yaml") for c in candidates},
        gates_dir=repo / GATES,
        gate=_newest_gate(repo / GATES),
        main_commit=_git(repo, "rev-parse", "HEAD").strip(),
        now=lambda: datetime.now(UTC),
        fetch=hf_fetcher if online else None,
    )


def _newest_gate(directory: Path) -> Gate:
    """The highest number, so v10 comes after v9."""
    numbers = [
        int(m[1]) for p in directory.glob("*") if (m := re.fullmatch(r"v([1-9]\d*)\.yaml", p.name))
    ]
    if not numbers:
        raise LifecycleError(f"there is no gate in {directory}")
    return Gate.load(directory / f"v{max(numbers)}.yaml")


def _ledger(args: argparse.Namespace) -> Ledger:
    if args.ledger_file is None:
        return read_ref(args.repo, args.ledger_ref)
    try:
        return Ledger.parse(args.ledger_file.read_bytes().decode("utf-8"))
    except OSError as e:
        raise LedgerError(f"cannot read the ledger: {e}") from None


def _to_github(variable: str, text: str) -> None:
    """Append to one of the files GitHub gives each step. Elsewhere there is none."""
    if path := os.environ.get(variable):
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(text)


def _report(text: str) -> None:
    print(text)
    _to_github("GITHUB_STEP_SUMMARY", f"{text}\n")


# ------------------------------------------------------------------ commands that only read


def _serve(args: argparse.Namespace) -> None:
    from lifecycle import serve

    app = serve.create_app(args.mlflow_uri, Study(args.repo / "third_party/rail-extract-lora"))
    serve.run(app, serve.HOST, args.port)


def _demo(args: argparse.Namespace) -> None:
    from lifecycle import demo

    if args.keep is None:
        with tempfile.TemporaryDirectory() as workdir:
            steps = demo.run_demo(Path(workdir), repo=args.repo)
    else:
        args.keep.mkdir(parents=True, exist_ok=True)
        if any((args.keep / name).exists() for name in (demo.LEDGER, demo.DATABASE)):
            raise LifecycleError(f"{args.keep} already holds a demo; choose an empty folder")
        steps = demo.run_demo(args.keep, repo=args.repo)
    print(demo.table(steps))
    if wrong := [s.action for s in steps if not s.ok]:
        raise LifecycleError(f"the demo did not go as expected: {', '.join(wrong)}")
    print(f"\nall {len(steps)} steps as expected")
    if args.keep is not None:
        print(f"kept {args.keep / demo.LEDGER} and {args.keep / demo.DATABASE}")


def _rebuild(args: argparse.Namespace) -> None:
    from lifecycle import registry  # MLflow takes seconds to import

    registry.rebuild(_context(args), _ledger(args), args.mlflow_uri)
    print(f"rebuilt {args.mlflow_uri}")


def _check(args: argparse.Namespace) -> None:
    from lifecycle import registry

    if found := registry.check(_context(args), _ledger(args), args.mlflow_uri):
        raise DriftError("MLflow differs from git:\n" + "\n".join(f"  - {x}" for x in found))
    print("MLflow matches git")


def _verify(args: argparse.Namespace) -> None:
    ledger = _ledger(args)
    found = decide.replay(_context(args), ledger) + _gate_changes(args.repo, ledger)
    if found:
        raise LedgerError("the ledger does not replay:\n" + "\n".join(f"  - {x}" for x in found))
    print(f"replayed {len(ledger.decisions)} decisions: all as recorded")


def _gate_changes(repo: Path, ledger: Ledger) -> list[str]:
    """A gated decision must still be explained by the gate it was made under. The ledger stores the
    measured values, not the thresholds, so an edited gate would otherwise replay as recorded."""
    found = []
    for d in ledger.decisions:
        if d.gate is None:
            continue
        path = f"{GATES}{d.gate}.yaml"
        done = subprocess.run(
            ["git", "-C", str(repo), "show", f"{d.main_commit}:{path}"], capture_output=True
        )
        current = repo / path
        if done.returncode or not current.is_file():
            found.append(f"decision {d.seq}: cannot compare {path} with commit {d.main_commit}")
        elif done.stdout != current.read_bytes():
            found.append(f"decision {d.seq}: {path} has changed since commit {d.main_commit}")
    return found


def _check_pr(args: argparse.Namespace) -> None:
    cid = _new_candidate(args.repo, args.base)
    if cid is None:
        _report("This pull request adds no new candidate.")
        return
    ctx, ledger = _context(args), _ledger(args)
    first = decide.next_undecided(ctx, ledger)
    if first not in (cid, None):
        raise LifecycleError(f"{first} has not been decided yet. Decide it before adding {cid}.")
    _report(_markdown(ctx, decide.evaluate(ctx, ledger, cid)))
    _report("This is a preview. The decision is made again from `main` after the merge.")


def _new_candidate(repo: Path, base: str) -> str | None:
    """The candidate a pull request adds, if its changes are allowed at all.

    Merged candidates and gates never change, because old decisions refer to them. A candidate
    comes alone, so a pull request cannot change the gate and use it at the same time."""
    diff = _git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base}...HEAD", "--")
    fields = diff.split("\0")[:-1]
    changes = dict(zip(fields[1::2], fields[::2], strict=True))
    frozen = [
        path
        for path, status in changes.items()
        if status != "A" and path.startswith((CANDIDATES, GATES)) and path.endswith(".yaml")
    ]
    if frozen:
        raise VerificationError(f"these files may not change once merged: {', '.join(frozen)}")
    added = [p for p in changes if p.startswith(CANDIDATES) and not p.endswith("/.gitkeep")]
    if not added:
        return None
    if wrong := [p for p in added if not re.fullmatch(rf"{CANDIDATES}[^/]+\.yaml", p)]:
        raise VerificationError(f"a candidate is {CANDIDATES}<id>.yaml, not {', '.join(wrong)}")
    if len(added) > 1:
        raise VerificationError(f"add one candidate per pull request, not {', '.join(added)}")
    if others := sorted(changes.keys() - set(added)):
        raise VerificationError(
            f"a pull request that adds a candidate may change nothing else: {', '.join(others)}"
        )
    return Path(added[0]).stem


def _evaluate(args: argparse.Namespace) -> None:
    ctx, ledger = _context(args), _ledger(args)
    cid = args.candidate or decide.next_undecided(ctx, ledger)
    if cid is None:
        _report("Every candidate has been decided.")
        _to_github("GITHUB_OUTPUT", "verdict=none\n")
        return
    result = decide.evaluate(ctx, ledger, cid)
    _report(_markdown(ctx, result))
    _to_github(
        "GITHUB_OUTPUT",
        f"verdict={result.verdict}\ncandidate={cid}\nchampion={result.champion or ''}\n",
    )


def _markdown(ctx: Context, e: Evaluation) -> str:
    lines = [f"## {e.candidate}: {HEADLINES[e.verdict]}", ""]
    if e.rules:
        lines += [f"Compared with the champion `{e.champion}`, using gate {ctx.gate.version}.", ""]
        lines += ["| Rule | Result | Detail |", "|---|---|---|"]
        lines += [
            f"| `{r.rule}` | {'passed' if r.passed else '**failed**'} | {r.detail} |"
            for r in e.rules
        ]
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ commands that write a decision


def _record(args: argparse.Namespace) -> None:
    ctx, ledger = _context(args), _ledger(args)
    given = (ctx, ledger, args.candidate, args.expected_champion or None)
    if args.kind == "decline":
        if not args.reviews:
            raise LifecycleError("a decline needs --reviews")
        reviewer, comment = _reviewer(args.reviews, "rejected")
        reason = comment or "rejected without a comment"
        after = decide.decline(*given, _meta(args, reviewer), reason)
    elif args.kind == "refuse":  # the gate refuses, not a person
        after = decide.refuse(*given, _meta(args, None))
    else:
        action = {"bootstrap": decide.bootstrap, "promote": decide.promote}[args.kind]
        after = action(*given, _meta(args, _approver(args)))
    _save(args, after)


def _rollback(args: argparse.Namespace) -> None:
    meta = _meta(args, _approver(args))
    _save(args, decide.rollback(_context(args), _ledger(args), args.to, args.reason, meta))


def _meta(args: argparse.Namespace, approver: str | None) -> Meta:
    return Meta(pr=args.pr, run_url=args.run_url, approver=approver)


def _approver(args: argparse.Namespace) -> str | None:
    """On a laptop nobody approves. The workflows always pass --reviews."""
    return _reviewer(args.reviews, "approved")[0] if args.reviews else None


def _reviewer(path: Path, needed: str) -> tuple[str, str]:
    """Who reviewed the run, and their comment. Every review must say the same: a re-run keeps the
    reviews of earlier attempts, and then it is unclear which one counts."""
    reviews = json.loads(path.read_text(encoding="utf-8"))
    states = [r["state"] for r in reviews]
    if set(states) != {needed}:
        raise LifecycleError(
            f"this needs a run that was {needed}; its reviews are: {', '.join(states) or 'none'}. "
            "Nothing was recorded. Start the workflow again for a new review."
        )
    logins = sorted({r["user"]["login"] for r in reviews})
    return ", ".join(logins), (reviews[-1].get("comment") or "").strip()


def _save(args: argparse.Namespace, ledger: Ledger) -> None:
    args.ledger_file.write_bytes(ledger.dump().encode("utf-8"))
    d = ledger.decisions[-1]
    _report(
        f"Decision {d.seq}: **{d.kind}** `{d.candidate}`. "
        f"The champion is `{d.champion_after}`. Reason: {d.reason}"
    )
