#!/usr/bin/env bash
# One-off: create cureboardhq/problems (public) and push this repository with the dedicated token.
# Never uses the personal account. The token stays in files (never in a command line or the output).
set -euo pipefail
cd "$(dirname "$0")/.."
TOKEN_FILE="$HOME/.env-secrets/github-cureboardhq-pat"
test -s "$TOKEN_FILE"
HDR=$(mktemp); chmod 600 "$HDR"; trap 'rm -f "$HDR"' EXIT
printf 'Authorization: token %s\n' "$(tr -d '[:space:]' < "$TOKEN_FILE")" > "$HDR"
export GIT_TOKEN_FILE="$TOKEN_FILE"
login=$(curl -fsS -H @"$HDR" https://api.github.com/user | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["login"])')
[ "$login" = "cureboardhq" ] || { echo "token belongs to $login, expected cureboardhq" >&2; exit 1; }
scopes=$(curl -fsSI -H @"$HDR" https://api.github.com/user | tr -d '\r' | awk -F': ' 'tolower($1)=="x-oauth-scopes"{print $2}')
case "$scopes" in *workflow*) ;; *) echo "token scopes: $scopes (workflow missing)" >&2; exit 1;; esac
if ! curl -fsS -o /dev/null -H @"$HDR" https://api.github.com/repos/cureboardhq/problems; then
  curl -fsS -o /dev/null -H @"$HDR" https://api.github.com/user/repos \
    -d '{"name":"problems","description":"Open health problems on open data, scored by a script anyone can read. cureboard.org/problems","homepage":"https://cureboard.org/problems","private":false,"has_wiki":false}'
fi
git -c credential.helper= -c 'credential.helper=!f() { echo username=cureboardhq; echo "password=$(tr -d "[:space:]" < "$GIT_TOKEN_FILE")"; }; f' \
  push "https://github.com/cureboardhq/problems.git" main:main
curl -fsS -o /dev/null -X POST -H @"$HDR" \
  https://api.github.com/repos/cureboardhq/problems/actions/workflows/leaderboard.yml/dispatches -d '{"ref":"main"}' \
  || echo "dispatch failed (workflows may need a few seconds to register): retry later" >&2
echo "pushed to github.com/cureboardhq/problems"
