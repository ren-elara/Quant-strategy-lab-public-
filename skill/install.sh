#!/usr/bin/env bash
# Install the Hermes skill without deleting user-managed files.
set -euo pipefail

skill_source="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${HERMES_SKILLS_DIR:-}" ]]; then
  skills_dir="$HERMES_SKILLS_DIR"
elif [[ -n "${HERMES_PROFILE_DIR:-}" ]]; then
  skills_dir="${HERMES_PROFILE_DIR%/}/skills"
else
  skills_dir="${HOME:?HOME must be set}/.hermes/skills"
fi
destination="${skills_dir%/}/quant-strategy-lab"

if mkdir -p -- "$destination" 2>/dev/null && [[ -d "$destination" && -w "$destination" ]]; then
  mkdir -p -- "$destination/scripts"
  cp -- "$skill_source/SKILL.md" "$skill_source/VERSION" "$destination/"
  cp -R -- "$skill_source/scripts/." "$destination/scripts/"
  printf 'Installed quant-strategy-lab %s to %s\n' "$(<"$skill_source/VERSION")" "$destination"
  exit 0
fi

printf '%s\n' 'The Hermes skills directory is not writable. Run these commands manually:'
printf '  mkdir -p %q %q\n' "$destination" "$destination/scripts"
printf '  cp -a %q %q %q/\n' "$skill_source/SKILL.md" "$skill_source/VERSION" "$destination"
printf '  cp -a %q/. %q/\n' "$skill_source/scripts" "$destination/scripts"
