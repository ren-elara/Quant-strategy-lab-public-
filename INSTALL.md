# Install Quant Strategy Lab

Quant Strategy Lab 1.0.0 requires Python 3.12 or newer. It runs on Linux and
macOS; the paper runner uses POSIX file locking. Network access is only needed
for installing dependencies, fetching research data, and live public-data
observation. The paper observer uses Binance's public spot REST endpoints and
requires no exchange credentials.

From a clean checkout, this is the one-command environment setup:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.lock
```

To install the packaged application and its console command instead of using
the repository lock directly:

```bash
.venv/bin/python -m pip install .
```

The wheel installs `quant-paper`; the equivalent module command is
`.venv/bin/python -m bot.paper`. Both support Python 3.12+.

If a deployment uses local environment variables, the optional convention is
`~/.secrets/env.sh`. Source it without printing it or enabling shell tracing:

```bash
if [ -r "$HOME/.secrets/env.sh" ]; then
  set -a
  . "$HOME/.secrets/env.sh"
  set +a
fi
```

No credentials are required for this public-data paper observer. Sourcing
secrets does not enable live execution; the bot has no private API client or
exchange order path. config/exchange.yaml records the proposed read-only and
trade-key variable names, but auto_trading_enabled defaults false and
bot.auto_mode.AutoExecutor cannot submit orders. Never store key values in
configuration, logs, or the repository.

Verify the environment and CLI before observing:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m bot.paper --version
.venv/bin/python -m bot.paper --help
.venv/bin/python -m bot.paper --config config/paper.example.yaml --dry-run
.venv/bin/python -m dashboard.generate
.venv/bin/python -m build --wheel
```

`--dry-run` validates the optional JSON/TOML/YAML runtime config without making
network requests or writing paper state. `--once` performs one public-data
observation and returns. Use `--root /path/to/state-root` to select the output
directory. For full local validation, run `bash scripts/e2e_check.sh`; a DNS
failure in the optional public-network observation is reported as a skip. The
test suite builds and installs a wheel in a temporary target when build tools
are installed, then checks module imports and the packaged config example.

The project is a research and paper-observation product. No strategy has
graduated to production use; the latest small-account feasibility screen
reported zero numeric passes. See [README.md](README.md), [CHANGELOG.md](CHANGELOG.md),
and the append-only [research log](research/RESEARCH_LOG.md) for evidence and
limits.
