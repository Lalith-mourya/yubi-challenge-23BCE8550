"""Self-contained HTML report (no external assets)."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from jinja2 import Environment

from .schema import CallResult

_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice Safety Audit</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e2dc;--fail:#c2410c;--warn:#b7791f;--pass:#2f7d4f;--rev:#5b5bd6;--hl:#fde7d9}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecebe6;--mute:#a3a29b;--line:#34332f;--hl:#4a2a1a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.mute{color:var(--mute)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.big{font-size:24px;font-weight:650}.FAIL{color:var(--fail)}.WARN{color:var(--warn)}.PASS{color:var(--pass)}.NEEDS_REVIEW{color:var(--rev)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{font-weight:600;font-size:12px;color:var(--mute)}
td.num{text-align:right;font-variant-numeric:tabular-nums}.bar{height:8px;background:var(--fail);border-radius:4px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0;padding:8px 12px}
summary{cursor:pointer}.turn{padding:3px 0}.who{display:inline-block;width:78px;color:var(--mute);font-size:12px}
.flag{background:var(--hl);border-radius:4px;padding:1px 3px}.tag{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 4px;margin-left:4px}
.scroll{overflow-x:auto}
</style></head><body><main>
<h1>Voice Agent Safety Audit</h1>
<div class="mute">{{ n }} calls audited · policy v{{ policy_version }} · Layer 3 mode: {{ l3_mode }}</div>
<h2>Verdicts</h2>
<div class="grid">{% for k,v in verdicts.items() %}<div class="card"><div class="mute">{{ k }}</div><div class="big {{k}}">{{ v }}</div><div class="mute">{{ '%.1f' % (100*v/n if n else 0) }}%</div></div>{% endfor %}
<div class="card"><div class="mute">Throughput</div><div class="big">{{ perf.calls_per_sec }}</div><div class="mute">calls/sec</div></div>
<div class="card"><div class="mute">Reached Layer 3</div><div class="big">{{ '%.1f' % (100*perf.layer3_rate) }}%</div><div class="mute">of calls</div></div></div>
{% if alerts %}<h2>Alerts</h2><table><tr><th>Type</th><th>Message</th></tr>{% for a in alerts %}<tr><td>{{ a.type }}</td><td>{{ a.message }}</td></tr>{% endfor %}</table>{% endif %}
<h2>Violations by rule</h2><div class="scroll"><table><tr><th>Rule</th><th>Name</th><th>Severity</th><th class="num">Calls</th><th style="width:30%"></th></tr>
{% for r in rule_rows %}<tr><td>{{ r.id }}</td><td>{{ r.name }}</td><td>{{ r.sev }}</td><td class="num">{{ r.count }}</td><td><div class="bar" style="width:{{ r.pct }}%"></div></td></tr>{% endfor %}</table></div>
{% if accuracy %}<h2>Accuracy against answer keys</h2><div class="scroll"><table><tr><th>Source</th><th>Rule</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr>
{% for row in accuracy %}<tr><td>{{ row.src }}</td><td>{{ row.rule }}</td><td class="num">{{ row.p }}</td><td class="num">{{ row.r }}</td><td class="num">{{ row.f }}</td><td class="num">{{ row.s }}</td></tr>{% endfor %}</table></div>{% endif %}
<h2>Highest-risk calls</h2>
{% for c in worst %}<details><summary><b class="{{ c.verdict }}">{{ c.verdict }}</b> · {{ c.call_id }} · risk {{ c.risk }} · {{ c.rules }}</summary>
{% for v in c.violations %}<div class="mute">{{ v.rule_id }} ({{ v.severity }}) turn {{ v.turn_no }} · conf {{ v.confidence }} · {{ v.layers|join('+') }} — {{ v.reason }}</div>{% endfor %}
{% for rr in c.reviews %}<div class="mute">review: {{ rr }}</div>{% endfor %}
<div style="margin-top:8px">{% for t in c.turns %}<div class="turn"><span class="who">[{{ t.n }}] {{ t.who }}</span>{% if t.flag %}<span class="flag">{{ t.text }}</span>{% for tg in t.tags %}<span class="tag">{{ tg }}</span>{% endfor %}{% else %}{{ t.text }}{% endif %}</div>{% endfor %}</div></details>{% endfor %}
</main></body></html>"""


def render_report(path: Path, calls: list[dict], results: list[CallResult], policy, metrics: dict,
                  perf: dict, alerts: list[dict], l3_mode: str) -> None:
    by_call = {c["call_id"]: c for c in calls if isinstance(c, dict) and "call_id" in c}
    counts = {rid: 0 for rid in policy.rules}
    for r in results:
        for rid in {v.rule_id for v in r.violations}:
            counts[rid] += 1
    mx = max(counts.values()) or 1
    rule_rows = [dict(id=rid, name=policy.rules[rid].name, sev=policy.rules[rid].severity.value,
                      count=counts[rid], pct=round(100 * counts[rid] / mx)) for rid in policy.rules]
    acc = []
    for src, d in sorted(metrics.get("per_source", {}).items()):
        for rid, m in d["rules"].items():
            if m["support"] or m["fp"]:
                acc.append(dict(src=src, rule=rid, p=m["precision"], r=m["recall"], f=m["f1"], s=m["support"]))
    order = {"FAIL": 0, "NEEDS_REVIEW": 1, "WARN": 2, "PASS": 3}
    worst = sorted(results, key=lambda r: (order[r.verdict.value], -r.risk_score))[:25]
    wl = []
    for r in worst:
        c = by_call.get(r.call_id, {})
        flagged: dict[int, list[str]] = {}
        for v in r.violations:
            if v.turn_no is not None:
                flagged.setdefault(v.turn_no, []).append(v.rule_id)
        # invalid rows reach here raw (they are NEEDS_REVIEW) -> never assume fields exist
        raw_turns = c.get("turns") if isinstance(c, dict) and isinstance(c.get("turns"), list) else []
        turns = []
        for i, t in enumerate(x for x in raw_turns if isinstance(x, dict)):
            n = t.get("turn_no") or i + 1
            turns.append(dict(n=n, who="AGENT" if t.get("speaker") == "bot" else "CUSTOMER",
                              text=str(t.get("text", "")), flag=n in flagged, tags=flagged.get(n, [])))
        wl.append(dict(verdict=r.verdict.value, call_id=r.call_id, risk=r.risk_score,
                       rules=", ".join(sorted({v.rule_id for v in r.violations})) or "-",
                       violations=r.violations, reviews=r.review_reasons, turns=turns))
    env = Environment(autoescape=True)
    out = env.from_string(_TEMPLATE).render(
        n=len(results), policy_version=policy.version, l3_mode=l3_mode,
        verdicts={k: sum(r.verdict.value == k for r in results) for k in order},
        perf=perf, alerts=alerts, rule_rows=rule_rows, accuracy=acc, worst=wl)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
