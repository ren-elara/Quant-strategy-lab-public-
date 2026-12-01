#!/usr/bin/env bash
# Run the product checks against this checkout; paper state is isolated in /tmp.
set -uo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
python_bin="$repo_root/.venv/bin/python"
labels=()
statuses=()
pass_count=0
skip_count=0
fail_count=0

record() {
  labels+=("$1")
  statuses+=("$2")
  case "$2" in
    PASS) ((pass_count += 1)) ;;
    SKIP) ((skip_count += 1)) ;;
    *) ((fail_count += 1)) ;;
  esac
}

summary() {
  printf '\nProduct check summary:\n'
  for i in "${!labels[@]}"; do
    printf '  %-24s %s\n' "${labels[$i]}" "${statuses[$i]}"
  done
  printf 'Totals: %d passed, %d skipped, %d failed\n' "$pass_count" "$skip_count" "$fail_count"
  if (( fail_count )); then
    printf '%s\n' 'RESULT: FAIL'
    return 1
  fi
  printf '%s\n' 'RESULT: PASS'
}

if [[ ! -x "$python_bin" ]]; then
  printf '%s\n' 'Missing .venv/bin/python. Run the one-command setup in INSTALL.md first.' >&2
  record 'virtual environment' FAIL
  summary
  exit 1
fi
if "$python_bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  record 'Python 3.12+ environment' PASS
else
  record 'Python 3.12+ environment' FAIL
fi

if "$python_bin" -m pytest -q; then
  record 'pytest -q' PASS
else
  record 'pytest -q' FAIL
fi

temp_dir="$(mktemp -d "${TMPDIR:-/tmp}/quant-lab-e2e.XXXXXX")"
trap 'rm -rf -- "$temp_dir"' EXIT
if "$python_bin" -m dashboard.generate --output "$temp_dir/dashboard.html"; then
  if [[ -s "$temp_dir/dashboard.html" ]]; then
    record 'dashboard generation' PASS
  else
    record 'dashboard generation' FAIL
  fi
else
  record 'dashboard generation' FAIL
fi

paper_log="$temp_dir/paper.log"
if command -v timeout >/dev/null 2>&1; then
  timeout 120 "$python_bin" -m bot.paper --once --root "$temp_dir/paper-root" >"$paper_log" 2>&1
  paper_status=$?
else
  "$python_bin" -m bot.paper --once --root "$temp_dir/paper-root" >"$paper_log" 2>&1
  paper_status=$?
fi
cat "$paper_log"
if (( paper_status == 0 )); then
  record 'public paper --once' PASS
elif grep -Eiq 'NameResolutionError|Failed to resolve|Temporary failure in name resolution|Name or service not known|nodename nor servname' "$paper_log"; then
  printf '%s\n' 'Public endpoint DNS resolution failed; paper network check skipped as documented.'
  record 'public paper --once' SKIP
else
  printf 'Paper cycle exited with status %d.\n' "$paper_status" >&2
  record 'public paper --once' FAIL
fi

summary
