"""Render recorded lab evidence: python -m dashboard.generate.

Only the standard library is used. Independent benchmark accounts and cost
scenarios are never added together to invent a portfolio. If a future runner
exports portfolio_equity.csv (timestamp,equity), it is shown directly; otherwise
the chart explicitly falls back to separate closed-trade shadow accounts.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = ("Symbol", "Interval", "Scenario", "Strategy")
REQUIRED = {
    "benchmark_results.csv": {*IDENTITY, "Window", "Net PnL", "Profit Factor",
                              "Win Rate %", "Trade Count"},
    "shadow_trades.csv": {*IDENTITY, "exit", "available_at", "pnl", "reason"},
    "health_gates.csv": {*IDENTITY, "evaluation", "healthy", "reason",
                         "trade_count_90d", "profit_factor_90d", "frequency"},
}


def number(value):
    """Missing/NaN is unknown, never zero; infinity is a legitimate PF."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def fmt(value, digits=2):
    value = number(value)
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "∞" if value > 0 else "−∞"
    return f"{value:,.{digits}f}"


def stamp(value):
    """Normalize actual timestamps before sorting (spaces and T may mix)."""
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError(f"Timezone required: {value}")
    return result.astimezone(timezone.utc)


def utc(value):
    return stamp(value).isoformat(timespec="seconds").replace("+00:00", "Z")


def read_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        return list(reader)


def identity(row):
    return tuple(row[key] for key in IDENTITY)


def attrs(row):
    return (f'data-symbol="{escape(row["Symbol"], quote=True)}" '
            f'data-scenario="{escape(row["Scenario"], quote=True)}"')


def table(headers, rows, *, empty="No recorded rows.", table_id=""):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(rows) or f'<tr><td colspan="{len(headers)}">{escape(empty)}</td></tr>'
    return (f'<div class="table-scroll"><table id="{table_id}">'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def cells(values):
    return "".join(f"<td>{escape(str(value))}</td>" for value in values)


def initial_capital(leaderboard):
    # This is a recorded benchmark convention, not an invented account balance.
    match = re.search(r"(?:starts? (?:flat )?(?:with|at)|rows start at)\s*\$([\d,]+(?:\.\d+)?)",
                      leaderboard, re.IGNORECASE)
    return number(match[1].replace(",", "")) if match else None


def chart_series(root, shadow, manifest, capital):
    series = []
    portfolio = root / "portfolio_equity.csv"
    if portfolio.exists():
        rows = read_csv(portfolio, {"timestamp", "equity"})
        points = []
        for row in sorted(rows, key=lambda r: stamp(r["timestamp"])):
            equity = number(row["equity"])
            if equity is None or not math.isfinite(equity):
                raise ValueError("portfolio_equity.csv: equity must be finite")
            points.append([utc(row["timestamp"]), equity])
        if points:
            series.append({"label": "Recorded portfolio", "kind": "portfolio", "points": points,
                           "note": "Recorded portfolio equity from portfolio_equity.csv."})
    if capital is None or not math.isfinite(capital):
        return series
    groups = {}
    for row in shadow:
        groups.setdefault(identity(row), []).append(row)
    for key, rows in sorted(groups.items()):
        metadata = manifest.get("history", {}).get(key[0], manifest)
        if not metadata.get("split"):
            continue
        start = stamp(metadata["split"])
        balance = capital
        points = [[utc(start), balance]]
        for row in sorted(rows, key=lambda r: stamp(r["available_at"])):
            pnl = number(row["pnl"])
            if pnl is None or not math.isfinite(pnl):
                raise ValueError("shadow_trades.csv: P&L must be finite")
            if stamp(row["exit"]) < start or stamp(row["available_at"]) < stamp(row["exit"]):
                raise ValueError("shadow_trades.csv: invalid OOS exit/availability")
            balance += pnl
            timestamp = utc(row["available_at"])
            if points[-1][0] == timestamp:
                points[-1][1] = balance
            else:
                points.append([timestamp, balance])
        series.append({"label": f"{key[0]} · {key[1]} · {key[3]} · {key[2]} · SHADOW",
                       "kind": "shadow", "points": points,
                       "note": "Independent shadow account reconstructed from recorded closed-trade net P&L. "
                               f"Initial ${fmt(capital)} from LEADERBOARD.md; no intratrade mark-to-market. "
                               "Base/stress lanes are alternatives and are never pooled."})
    return series


def svg_chart(points, *, logarithmic=False):
    """Server-rendered inline SVG, also visible when JavaScript is disabled."""
    if not points:
        return '<p class="empty">No equity series exported. No curve has been inferred from summary metrics.</p>'
    values = [p[1] for p in points]
    if logarithmic and min(values) <= 0:
        raise ValueError("Log scale requires positive equity")
    transform = math.log if logarithmic else float
    lo, hi = min(map(transform, values)), max(map(transform, values))
    pad = (hi - lo) * .08 if hi != lo else max(abs(lo) * .01, .01)
    lo, hi = lo - pad, hi + pad
    times = [stamp(p[0]).timestamp() for p in points]
    duration = times[-1] - times[0] or 1
    coords = [(90 + (t - times[0]) / duration * 880,
               230 - (transform(v) - lo) / (hi - lo) * 200)
              for t, v in zip(times, values)]
    path = " ".join(f'{"M" if i == 0 else "L"}{x:.2f},{y:.2f}'
                    for i, (x, y) in enumerate(coords))
    labels = []
    for fraction in (0, .5, 1):
        y = 230 - fraction * 200
        level = lo + fraction * (hi - lo)
        value = math.exp(level) if logarithmic else level
        labels.append(f'<line x1="90" y1="{y}" x2="970" y2="{y}" class="gridline"/>'
                      f'<text x="76" y="{y + 4}" text-anchor="end">{fmt(value)}</text>')
    return ('<svg viewBox="0 0 1000 280" role="img" aria-label="Recorded equity in dollars over UTC time">'
            + "".join(labels) + f'<path d="{path}" class="equity-line"/>'
            + f'<text x="90" y="265">{escape(points[0][0])}</text>'
            + f'<text x="970" y="265" text-anchor="end">{escape(points[-1][0])}</text></svg>')


def render(root=ROOT):
    root = Path(root)
    sources = {name: read_csv(root / name, columns) for name, columns in REQUIRED.items()}
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    leaderboard = (root / "LEADERBOARD.md").read_text(encoding="utf-8")
    benchmarks, shadow, gates = (sources[name] for name in REQUIRED)
    latest = {}
    for row in gates:
        key = identity(row)
        if key not in latest or stamp(row["evaluation"]) > stamp(latest[key]["evaluation"]):
            latest[key] = row
    capital = initial_capital(leaderboard)
    series = chart_series(root, shadow, manifest, capital)
    input_paths = [root / name for name in (*REQUIRED, "LEADERBOARD.md", "data/manifest.json")]
    for name in ("portfolio_equity.csv", "executed_trades.csv"):
        if (root / name).exists():
            input_paths.append(root / name)
    as_of = datetime.fromtimestamp(max(p.stat().st_mtime for p in input_paths), timezone.utc)
    generated = datetime.now(timezone.utc)
    killed = (root / "kill_switch").exists()

    coverage = []
    for label, records in (("Cache", manifest.get("symbols", {})), ("History", manifest.get("history", {}))):
        for symbol, metadata in records.items():
            frames = metadata.get("timeframes", {})
            period = frames.get("1m", {}).get("coverage", {})
            start = period.get("start", metadata.get("start", manifest.get("start", "n/a")))
            end = period.get("end", metadata.get("end", manifest.get("end", "n/a")))
            counts = " · ".join(f'{interval}: {fmt(item.get("rows"), 0)} bars' for interval, item in frames.items())
            coverage.append(f'<div><strong>{escape(label)} / {escape(symbol)}</strong>'
                            f'<p class="mono">{escape(str(start))} → {escape(str(end))} (exclusive)</p>'
                            f'<p>{escape(str(metadata.get("source", "Source not recorded")))} · {escape(counts)}</p></div>')

    cards = []
    oos = [r for r in benchmarks if r["Window"] == "OOS"]
    for row in sorted(oos, key=lambda r: (not r["Strategy"].startswith(("06_", "07_", "08_", "09_")), identity(r))):
        gate = latest.get(identity(row))
        if gate:
            active = gate["healthy"].lower() == "true" and gate["frequency"].lower() == "true"
            status = "ACTIVE" if active else "BENCHED"
            reason = f'{gate["reason"]} · evaluated {utc(gate["evaluation"])}'
        else:
            status = "BENCHED" if row.get("Status", "").lower().startswith("benched") else "UNASSESSED"
            reason = row.get("Status") or "No daily health gate exported for this baseline"
        hidden = "" if row["Symbol"] == "BTC" and row["Scenario"] == "base" else " hidden"
        pnl = number(row["Net PnL"])
        tone = "negative" if pnl is not None and pnl < 0 else ""
        metrics = [("Net P&L · $", fmt(row["Net PnL"])), ("Profit factor", fmt(row["Profit Factor"], 3)),
                   ("Win rate · %", fmt(row["Win Rate %"])), ("Closed trades", fmt(row["Trade Count"], 0)),
                   ("Executed · simulated", fmt(row["Trade Count"], 0)),
                   ("Shadow trades", fmt(row.get("Shadow Trade Count"), 0))]
        cards.append(f'<article class="card" {attrs(row)}{hidden}><div class="card-top">'
                     f'<span class="eyebrow">{escape(row["Symbol"])} / {escape(row["Interval"])} / {escape(row["Scenario"])}</span>'
                     f'<span class="badge {status.lower()}">{status}</span></div>'
                     f'<h3>{escape(row["Strategy"])}</h3><dl class="metrics {tone}">'
                     + "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in metrics)
                     + f'</dl><p class="reason">{escape(reason)}</p>'
                     '<p class="muted">Regime: unavailable · not exported in the source files</p></article>')

    days = sorted({stamp(r["evaluation"]).date() for r in gates}, reverse=True)[:30]
    audit = []
    for row in sorted(gates, key=lambda r: (stamp(r["evaluation"]), identity(r)), reverse=True):
        if stamp(row["evaluation"]).date() not in days:
            continue
        healthy = row["healthy"].lower() == "true" and row["frequency"].lower() == "true"
        audit.append(f'<tr {attrs(row)}>' + cells([utc(row["evaluation"]), row["Strategy"], row["Symbol"],
                     row["Interval"], row["Scenario"], fmt(row["trade_count_90d"], 0),
                     fmt(row["profit_factor_90d"], 3), row["frequency"],
                     "ACTIVE" if healthy else "BENCHED", row["reason"]]) + '</tr>')

    trades = [{**row, "lane": "SHADOW"} for row in shadow]
    executed_path = root / "executed_trades.csv"
    if executed_path.exists():
        trades += [{**row, "lane": "EXECUTED (simulated)"} for row in read_csv(
            executed_path, {*IDENTITY, "exit", "available_at", "pnl", "reason"})]
    # Last 30 per symbol/scenario so changing the controls never hides a lane
    # simply because another experiment has more recent trades.
    recent, counts = [], {}
    for row in sorted(trades, key=lambda r: stamp(r["available_at"]), reverse=True):
        key = row["Symbol"], row["Scenario"]
        counts[key] = counts.get(key, 0) + 1
        if counts[key] <= 30:
            recent.append(f'<tr {attrs(row)}>' + cells([utc(row["exit"]), utc(row["available_at"]),
                          row["lane"], row["Strategy"], row["Symbol"], row["Interval"],
                          row["Scenario"], fmt(row["pnl"]), row["reason"]]) + '</tr>')

    rankings = []
    scenario = None
    for line in leaderboard.splitlines():
        if line.strip() in ("### Base", "### Stress"):
            scenario = line.strip().split()[-1].lower()
        elif line.startswith("## "):
            scenario = None
        elif scenario and line.startswith("| "):
            values = [v.strip() for v in line.strip().strip("|").split("|")]
            if len(values) == 5 and re.match(r"^\d\d_", values[0]):
                rankings.append(f'<tr data-scenario="{scenario}">' + cells([scenario, *values]) + '</tr>')

    symbols = sorted({r["Symbol"] for r in benchmarks})
    scenarios = sorted({r["Scenario"] for r in benchmarks})
    options = lambda values: "".join(f'<option value="{escape(v, quote=True)}">{escape(v)}</option>' for v in values)
    selectors = (f'<label>Market <select id="symbol">{options(symbols)}</select></label>'
                 f'<label>Costs <select id="scenario">{options(scenarios)}</select></label>')
    chart_options = "".join(f'<option value="{i}">{escape(item["label"])}</option>' for i, item in enumerate(series))
    portfolio_recorded = bool(series and series[0]["kind"] == "portfolio")
    portfolio_notice = "" if portfolio_recorded else "Portfolio equity unavailable: the runner exports independent accounts, not a portfolio. "
    chart_note = portfolio_notice + (series[0]["note"] if series else "No recorded equity series is available.")
    payload = json.dumps(series, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    gate_as_of = utc(max((stamp(r["evaluation"]) for r in gates))) if gates else "n/a"
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark"><title>Quant Strategy Lab · Research monitor</title>
<style>{STYLE}</style></head><body><main>
<header><div><p class="eyebrow">BTC-USDT / STRATEGY RESEARCH</p><h1>Quant Strategy Lab</h1>
<p class="muted">Evidence before allocation.</p></div><div class="header-status"><span class="badge">PAPER / RESEARCH</span>
<p class="mono">Outputs as of {utc(as_of)}</p><p class="muted">Generated {utc(generated)} · live runtime not connected</p></div></header>
<section aria-labelledby="coverage-title"><h2 id="coverage-title">Data coverage</h2><div class="coverage">{''.join(coverage)}</div>
<p class="muted">Coverage is historical; it does not certify a current market feed. Last recorded gate: <span class="mono">{gate_as_of}</span>.</p></section>
<section aria-labelledby="equity-title"><div class="section-top"><h2 id="equity-title">Portfolio equity</h2>
<label class="toggle"><input id="log-scale" type="checkbox"> Log scale</label></div>
<p id="chart-note" class="muted" data-portfolio-notice="{escape(portfolio_notice, quote=True)}">{escape(chart_note)}</p>
<label class="series-label">Account <select id="equity-series" {'disabled' if not series else ''}>{chart_options}</select></label>
<div id="chart">{svg_chart(series[0]['points'] if series else [])}</div><p id="chart-value" class="mono muted" aria-live="polite"></p>
<script type="application/json" id="equity-data">{payload}</script></section>
<section aria-labelledby="strategies-title"><div class="section-top"><h2 id="strategies-title">Strategy accounts</h2><div class="filters">{selectors}</div></div>
<p class="muted">OOS only · one card per experiment · net of modeled costs. Executed counts are backtest fills, not exchange orders.
Health is the last recorded evaluation, not live authorization. Baselines without gates remain UNASSESSED.</p>
<div class="cards">{''.join(cards) or '<p>No OOS benchmark rows recorded.</p>'}</div></section>
<section aria-labelledby="gates-title"><h2 id="gates-title">Health-gate audit</h2>
<p class="muted">Last 30 UTC evaluation dates, all recorded lanes; market/cost filters apply. These child gates do not implement PLAN 09 promotion gates.</p>
{table(['Evaluation · UTC', 'Strategy', 'Market', 'Interval', 'Costs', 'Trades / 90d', 'PF / 90d', 'Frequency', 'Gate', 'Reason'], audit, table_id='audit')}</section>
<section aria-labelledby="trades-title"><h2 id="trades-title">Recent trades</h2>
<p class="muted">Last 30 records per market/cost pair, sorted by evidence availability. {'Executed ledger loaded.' if executed_path.exists() else 'Executed-trade ledger not exported; only real shadow records are shown. Summary execution counts appear on the cards.'}</p>
{table(['Exit · UTC', 'Available · UTC', 'Lane', 'Strategy', 'Market', 'Interval', 'Costs', 'Net P&L · $', 'Reason'], recent, table_id='trades')}</section>
<section aria-labelledby="rank-title"><h2 id="rank-title">Leaderboard reference</h2>
<p class="muted">Verbatim pooled OOS rankings from LEADERBOARD.md, across BTC/ETH/timeframes. Cost filter applies; market filter does not.
Overlapping experiments and mixed evaluation windows are descriptive only, not a portfolio.</p>
{table(['Costs', 'Strategy', 'Profit factor', 'Win rate · %', 'Trades', 'Expectancy · $ / trade'], rankings, table_id='ranking')}</section>
<section class="controls" aria-labelledby="controls-title"><div><h2 id="controls-title">Operator controls</h2>
<p id="kill-state" class="mono {'negative' if killed else 'muted'}">{'KILL SWITCH LATCHED · kill_switch exists' if killed else 'Kill switch clear · no kill_switch file'}</p>
<p class="muted">Writes a persistent repository-root kill_switch marker. This lab has no live executor consuming it;
the marker alone does not cancel exchange orders or flatten positions. No browser reset is provided.</p></div>
<div class="actions"><button id="regenerate">Regenerate report</button><button class="danger" id="kill-switch" {'disabled' if killed else ''}>Latch kill switch</button></div>
<p id="control-status" role="status" aria-live="polite">Controls require <code>python -m dashboard.server</code> on localhost.</p></section>
<footer>Sources: benchmark_results.csv · shadow_trades.csv · health_gates.csv · LEADERBOARD.md · data/manifest.json.
Unknown values remain n/a. No live-performance claim.</footer>
<noscript><p>JavaScript is disabled. The initial chart and BTC/base cards are visible; filters and operator controls need JavaScript.</p></noscript>
</main><script>{SCRIPT}</script></body></html>'''


def generate(root=ROOT, output=None):
    """Atomically replace HTML only after every required input renders."""
    root = Path(root)
    output = Path(output) if output is not None else root / "dashboard/index.html"
    document = render(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=".index-", suffix=".html", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(document)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


STYLE = r'''
:root{--bg:#0b1016;--panel:#10171f;--text:#dce5ed;--muted:#8a9baa;--line:#23303c;--accent:#77cbbb;--red:#ef9a9a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.65 system-ui,-apple-system,sans-serif}
main{max-width:1440px;margin:auto;padding:48px 44px}header,.section-top,.card-top,.filters,.actions{display:flex;align-items:center;justify-content:space-between;gap:20px}
header{align-items:flex-start;margin-bottom:44px}.header-status{text-align:right}h1{font-size:30px;letter-spacing:-1px;margin:2px 0 4px;font-weight:600}
h2{font-size:18px;letter-spacing:-.3px;margin:0 0 12px;font-weight:550}h3{font-size:14px;font-weight:550;overflow-wrap:anywhere;margin:20px 0}
p{margin:6px 0 12px}section{padding:30px 0;border-top:1px solid var(--line)}.eyebrow{color:var(--muted);font-size:10px;letter-spacing:1.5px}
.mono,dd,td,select,button,code,svg text{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
.muted,dt,footer{color:var(--muted)}.negative{color:var(--red)}.badge{display:inline-block;border:1px solid var(--line);border-radius:4px;padding:3px 8px;font:10px/1.5 ui-monospace,monospace;letter-spacing:.6px;white-space:nowrap}
.active{color:var(--accent)}.benched{color:var(--red)}.unassessed{color:var(--muted)}.coverage{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:24px}.coverage p{font-size:12px;overflow-wrap:anywhere}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(315px,1fr));gap:18px;margin-top:24px}.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:22px}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:20px 24px;margin:0 0 22px}.metrics div{min-width:0}.metrics dt{font:11px/1.5 system-ui,sans-serif}.metrics dd{font-size:20px;color:var(--text);margin:3px 0 0}.metrics.negative div:first-child dd{color:var(--red)}
.reason{color:var(--muted);font-size:12px;overflow-wrap:anywhere}.card>.muted{font-size:11px;margin:0}.table-scroll{overflow:auto;margin-top:22px}table{width:100%;border-collapse:collapse;font-size:11px;white-space:nowrap}th{font:11px/1.4 system-ui,sans-serif;color:var(--muted);text-align:left;padding:12px 14px;border-bottom:1px solid var(--line)}td{text-align:left;padding:12px 14px;border-bottom:1px solid #19232d}#audit th:nth-child(6),#audit td:nth-child(6),#audit th:nth-child(7),#audit td:nth-child(7),#trades th:nth-child(8),#trades td:nth-child(8),#ranking th:nth-child(n+3),#ranking td:nth-child(n+3){text-align:right}tbody tr:hover{background:var(--panel)}
select,button{color:var(--text);background:var(--panel);border:1px solid #364552;border-radius:4px;padding:9px 12px;font-size:11px}button{cursor:pointer}button:hover{border-color:var(--accent)}button:disabled{opacity:.5;cursor:default}button.danger{border-color:#855252;color:var(--red)}label{color:var(--muted);font-size:12px}label select{margin-left:8px}.series-label{display:block;margin:20px 0}#equity-series{max-width:100%;margin:8px 0;display:block}input{accent-color:var(--accent)}
svg{display:block;width:100%;height:auto;min-height:180px}svg text{fill:var(--muted);font-size:11px}.gridline{stroke:var(--line);stroke-width:1}.equity-line{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round;vector-effect:non-scaling-stroke}.empty{padding:50px 0;color:var(--muted)}.controls{margin-top:10px}.actions{justify-content:flex-start;margin:20px 0}footer{font-size:11px;padding:24px 0}a{color:var(--accent)}[hidden]{display:none!important}:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
@media(max-width:700px){main{padding:28px 18px}header,.section-top{align-items:flex-start;flex-direction:column}.header-status{text-align:left}.cards{grid-template-columns:1fr}.filters{flex-wrap:wrap}.coverage{grid-template-columns:1fr}.badge{font-size:9px}}
'''

SCRIPT = r'''
const series = JSON.parse(document.getElementById('equity-data').textContent);
const chart = document.getElementById('chart'), account = document.getElementById('equity-series');
const log = document.getElementById('log-scale');
const format = n => n.toLocaleString('en-US', {minimumFractionDigits:2,maximumFractionDigits:2});
function draw() {
  const item = series[Number(account.value)];
  if (!item) return;
  const note=document.getElementById('chart-note');
  note.textContent=note.dataset.portfolioNotice+item.note;
  const points = item.points, values = points.map(p=>p[1]);
  log.disabled = values.some(v=>v<=0);
  if (log.disabled) log.checked=false;
  const f = log.checked ? Math.log : Number, ys=values.map(f);
  let lo=Math.min(...ys), hi=Math.max(...ys);
  const pad=hi===lo ? Math.max(Math.abs(lo)*.01,.01) : (hi-lo)*.08;
  lo-=pad; hi+=pad;
  const times=points.map(p=>Date.parse(p[0])), span=times.at(-1)-times[0] || 1;
  const ns='http://www.w3.org/2000/svg';
  const node=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
  const svg=node('svg',{viewBox:'0 0 1000 280',role:'img','aria-label':item.label+' equity in dollars over UTC time'});
  for(const t of [0,.5,1]) {
    const y=230-t*200, level=lo+t*(hi-lo);
    svg.append(node('line',{x1:90,y1:y,x2:970,y2:y,class:'gridline'}));
    svg.append(node('text',{x:76,y:y+4,'text-anchor':'end'},format(log.checked?Math.exp(level):level)));
  }
  const d=points.map((p,i)=>(i?'L':'M')+(90+(times[i]-times[0])/span*880).toFixed(2)+','+(230-(f(p[1])-lo)/(hi-lo)*200).toFixed(2)).join(' ');
  svg.append(node('path',{d,class:'equity-line'}));
  svg.append(node('text',{x:90,y:265},points[0][0]));
  svg.append(node('text',{x:970,y:265,'text-anchor':'end'},points.at(-1)[0]));
  chart.replaceChildren(svg);
  document.getElementById('chart-value').textContent=item.label+' · Last $'+format(values.at(-1))+' · '+(log.checked?'Log':'Linear')+' scale'+(log.disabled?' · Log unavailable for nonpositive equity':'');
}
function filter() {
  const symbol=document.getElementById('symbol').value, scenario=document.getElementById('scenario').value;
  document.querySelectorAll('[data-scenario]').forEach(n=>{
    n.hidden=n.dataset.scenario!==scenario || (n.dataset.symbol && n.dataset.symbol!==symbol);
  });
}
account.addEventListener('change',draw); log.addEventListener('change',draw);
document.getElementById('symbol').addEventListener('change',filter);
document.getElementById('scenario').addEventListener('change',filter);
draw(); filter();
const status=document.getElementById('control-status');
async function post(path, button) {
  button.disabled=true;
  try {
    const response=await fetch(path,{method:'POST',headers:{'X-Dashboard-Request':'1'}});
    const result=await response.json();
    if(!response.ok) throw new Error(result.error || 'Request failed');
    status.textContent=result.message;
    if(result.latched) {
      document.getElementById('kill-state').textContent='KILL SWITCH LATCHED · kill_switch exists';
      document.getElementById('kill-state').className='mono negative';
      document.getElementById('kill-switch').disabled=true;
    }
    if(result.regenerated) location.reload();
  } catch(error) {
    status.textContent='Control not confirmed: '+error.message+'. Use python -m dashboard.server and check the kill_switch file.';
    button.disabled=false;
  }
}
if(location.protocol==='file:') {
  document.getElementById('regenerate').disabled=true;
  document.getElementById('kill-switch').disabled=true;
} else {
  document.getElementById('regenerate').addEventListener('click',e=>post('/regenerate',e.currentTarget));
  document.getElementById('kill-switch').addEventListener('click',e=>{
    if(confirm('Latch the persistent kill_switch marker? This does not itself cancel orders or flatten positions.')) post('/kill-switch',e.currentTarget);
  });
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Lab output directory")
    parser.add_argument("--output", type=Path, help="Default: ROOT/dashboard/index.html")
    args = parser.parse_args()
    print(f"Generated {generate(args.root, args.output)}")


if __name__ == "__main__":
    main()
