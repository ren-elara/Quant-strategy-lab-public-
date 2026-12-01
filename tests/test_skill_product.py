"""Hermes metadata, installer behavior, and first/repeat setup paths."""
import os
from pathlib import Path
import shutil
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_skill_frontmatter_and_version_follow_product_conventions():
    text = (ROOT / "skill/SKILL.md").read_text()
    pieces = text.split("---", 2)
    assert len(pieces) == 3
    metadata = yaml.safe_load(pieces[1])
    assert metadata["name"] == "quant-strategy-lab"
    assert metadata["description"].startswith("Use when ")
    assert len(metadata["description"]) <= 60
    assert (ROOT / "skill/VERSION").read_text().strip() == "1.0.0"


def test_hermes_installer_is_idempotent_and_copies_skill_and_scripts(tmp_path):
    skills = tmp_path / "hermes-profile" / "skills"
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["HERMES_SKILLS_DIR"] = str(skills)
    command = ["bash", str(ROOT / "skill/install.sh")]

    first = subprocess.run(command, env=env, text=True, capture_output=True)
    second = subprocess.run(command, env=env, text=True, capture_output=True)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert "Installed quant-strategy-lab 1.0.0" in first.stdout
    destination = skills / "quant-strategy-lab"
    assert (destination / "SKILL.md").read_bytes() == (ROOT / "skill/SKILL.md").read_bytes()
    assert (destination / "VERSION").read_text().strip() == "1.0.0"
    assert (destination / "scripts/run_all.sh").read_bytes() == (ROOT / "skill/scripts/run_all.sh").read_bytes()


def test_hermes_installer_prints_exact_manual_copy_steps_when_unwritable(tmp_path):
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["HERMES_SKILLS_DIR"] = "/proc/quant-strategy-lab-skills"
    result = subprocess.run(["bash", str(ROOT / "skill/install.sh")], env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0
    assert "Run these commands manually" in result.stdout
    assert "mkdir -p /proc/quant-strategy-lab-skills/quant-strategy-lab" in result.stdout
    assert "cp -a" in result.stdout and "SKILL.md" in result.stdout and "run_all.sh" not in result.stdout


def test_run_all_creates_venv_once_and_skips_repeat_install(tmp_path):
    repo = tmp_path / "repo"
    script_dir = repo / "skill/scripts"
    fake_bin = tmp_path / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    (repo / "research").mkdir()
    (repo / "research/PLAN.md").write_text("placeholder\n")
    (repo / "requirements.lock").write_text("test-dependency==1.0\n")
    shutil.copy2(ROOT / "skill/scripts/run_all.sh", script_dir / "run_all.sh")
    shim = """#!/usr/bin/env bash
set -e
stub_root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
if [[ "${1:-}" == "-" ]]; then
  [[ -f "$stub_root/.venv/fake-installed" ]]
elif [[ "${1:-}" == "-m" && "${2:-}" == "pip" && "${3:-}" == "install" ]]; then
  printf 'install\\n' >> "$stub_root/install-count"
  touch "$stub_root/.venv/fake-installed"
else
  printf 'unexpected fake python invocation: %s\\n' "$*" >&2
  exit 2
fi
"""
    fake_python3 = fake_bin / "python3"
    fake_python3.write_text("""#!/usr/bin/env bash
set -e
if [[ "${1:-}" == "-m" && "${2:-}" == "venv" ]]; then
  venv_dir="$3"
  mkdir -p "$venv_dir/bin"
  cat > "$venv_dir/bin/python" <<'FAKEPY'
""" + shim + """FAKEPY
  chmod +x "$venv_dir/bin/python"
  printf '%s\\n' 'fake venv created'
else
  exit 2
fi
""")
    fake_python3.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = str(fake_bin) + os.pathsep + env["PATH"]
    env["HOME"] = str(tmp_path)

    first = subprocess.run(["bash", str(script_dir / "run_all.sh"), "--setup-only"],
                           cwd=repo, env=env, text=True, capture_output=True)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "fake venv created" in first.stdout
    assert len((repo / "install-count").read_text().splitlines()) == 1

    second = subprocess.run(["bash", str(script_dir / "run_all.sh"), "--setup-only"],
                            cwd=repo, env=env, text=True, capture_output=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "fake venv created" not in second.stdout
    assert len((repo / "install-count").read_text().splitlines()) == 1
