#!/usr/bin/env bash
# Print the number of the pull request that added a candidate. Needs GH_TOKEN.
set -euo pipefail
file="registry/candidates/${1:?usage: find_pr.sh <candidate id>}.yaml"
added=$(git log --first-parent --diff-filter=A --format=%H -- "$file" | tail -n 1)
number=$(gh api "repos/$GITHUB_REPOSITORY/commits/${added:?no commit added $file}/pulls" \
  --jq '.[0].number // empty')
echo "${number:?no pull request added $file}"
