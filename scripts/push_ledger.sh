#!/usr/bin/env bash
# Commit the new decision in a checkout of the ledger branch, and push it once.
# Never retries and never forces: if the push is refused, somebody else decided first, and the gate
# must run again against the new champion.
set -euo pipefail
cd "${1:?usage: push_ledger.sh <ledger checkout>}"

message=$(tail -n 1 decisions.jsonl | jq -r '"Decision \(.seq): \(.kind) \(.candidate)"')
git add decisions.jsonl
git -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  commit --quiet --message "$message"
# gh reads GH_TOKEN, so the token is never written to a file or an argument.
git -c credential.helper= -c credential.helper='!gh auth git-credential' \
  push origin HEAD:refs/heads/ledger
