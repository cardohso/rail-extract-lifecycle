#!/usr/bin/env bash
# Stop if the rules, the models, the study or the code changed on main after this run started.
# A run can wait days for approval, or be started again weeks later.
set -euo pipefail
git fetch --quiet origin main
if ! git diff --quiet HEAD FETCH_HEAD -- gates registry src scripts third_party uv.lock; then
  echo "::error::main has changed since this run started. Start the workflow again from main."
  exit 1
fi
