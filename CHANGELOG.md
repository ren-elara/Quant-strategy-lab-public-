# Changelog

## 1.0.0 — Product completion

- Packaged the bot, shared runtime config schema, research modules, and
  dashboard as a versioned Python 3.12+ distribution. Added the `quant-paper`
  command and an installed-wheel import/CLI compatibility check.
- Added validated JSON, TOML, and YAML runtime configuration, paper CLI
  `--config`, `--dry-run`, `--root`, and `--version` options, and documented
  exit codes for usage/configuration (2), state lock (3), one-shot data or
  evaluation failure (4), and unrecoverable persisted state (5).
- Added a Hermes-compatible, repeatable skill installer and version marker.
  The research workflow helper now handles first-run environment creation
  and avoids reinstalling an already matching lock on repeat runs.
- Added a single-command product check covering the environment, test suite,
  dashboard generation, and one real public-data paper cycle.
- Research journey: causal indicators and next-open execution tests were
  expanded into daily health-gated shadow evaluation, rolling-fold diagnostics,
  and a small-account feasibility screen. The latest Task 22 screen reported
  zero numeric passes among 24 strategy/account/tier verdicts; 12 were blocked
  from empirical assessment by missing genuine minute perpetual trade/mark
  history, and 12 spot screens failed the quantitative gates. There are no
  graduated strategies. These results support research validation only.

### Current limits

- The paper observer is BTCUSDT spot public-data simulation; it does not send
  orders, use private endpoints, or connect live credentials.
- Perpetual funding, traded-price/mark-price history, and venue feasibility
  remain incomplete for some research claims. Missing evidence is treated as
  unknown or blocked, never as a pass.
- Existing historical evaluations are retrospective and do not replace fresh,
  preregistered out-of-sample confirmation. Synthetic shorts omit borrow and
  funding costs. No strategy is graduated or approved for deployment.
