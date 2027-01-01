"""Generate a self-contained, offline interactive HTML inspector for B3 traces."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.student_b.email_renderer import render_email
from src.student_b.population_agent import PersonaRecord
from src.student_b.profile_sampler import purchase_group

_ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inspecteur B3 — Clients Synthétiques</title>
<style>
  :root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --ink: #18202c;
    --muted: #5d6a7e;
    --border: #dfe4ec;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --ok: #15803d;
    --ok-soft: #dcfce7;
    --warn: #b45309;
    --warn-soft: #fef3c7;
    --bad: #b91c1c;
    --bad-soft: #fee2e2;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f141c;
      --card: #161d28;
      --ink: #e5ebf3;
      --muted: #93a1b5;
      --border: #263142;
      --accent: #60a5fa;
      --accent-soft: #172554;
      --ok: #4ade80;
      --ok-soft: #052e16;
      --warn: #fbbf24;
      --warn-soft: #451a03;
      --bad: #f87171;
      --bad-soft: #450a0a;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); font-size: 14px; line-height: 1.45;
  }
  h1 { margin: 0 0 4px; font-size: 20px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 14px; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px;
  }
  .kpi .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
  .kpi .value { font-size: 20px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .summary-table-wrap {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 14px; overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  tr:last-child td { border-bottom: none; }
  .layout { display: grid; grid-template-columns: 300px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden;
  }
  .sidebar-head { padding: 10px; border-bottom: 1px solid var(--border); }
  .search {
    width: 100%; padding: 7px 10px; border: 1px solid var(--border);
    border-radius: 7px; background: var(--bg); color: var(--ink); font-size: 13px;
  }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  .pill {
    border: 1px solid var(--border); background: var(--bg); color: var(--ink);
    border-radius: 999px; padding: 3px 9px; font-size: 11px; cursor: pointer;
  }
  .pill.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .cust-list { max-height: 68vh; overflow-y: auto; }
  .cust-item {
    padding: 9px 12px; border-bottom: 1px solid var(--border); cursor: pointer;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  .cust-item:hover { background: var(--bg); }
  .cust-item.selected { background: var(--accent-soft); border-left: 3px solid var(--accent); }
  .cust-id { font-weight: 600; font-variant-numeric: tabular-nums; }
  .cust-meta { font-size: 11px; color: var(--muted); }
  .badge {
    display: inline-block; font-size: 10px; font-weight: 600; padding: 2px 6px;
    border-radius: 999px; background: var(--bg); border: 1px solid var(--border);
  }
  .badge.ok { background: var(--ok-soft); color: var(--ok); border-color: transparent; }
  .badge.warn { background: var(--warn-soft); color: var(--warn); border-color: transparent; }
  .badge.bad { background: var(--bad-soft); color: var(--bad); border-color: transparent; }
  .detail { padding: 16px; display: flex; flex-direction: column; gap: 14px; }
  .step {
    border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px;
    background: var(--bg);
  }
  .step-title {
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
    color: var(--accent); margin-bottom: 8px;
  }
  .grid-kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 8px; }
  .kv { background: var(--card); border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px; }
  .kv .k { font-size: 11px; color: var(--muted); }
  .kv .v { font-weight: 600; font-variant-numeric: tabular-nums; }
  .arms-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
  .arm-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .arm-card h4 { margin: 0 0 6px; font-size: 13px; }
  .email-subj { font-weight: 600; font-size: 12px; margin-bottom: 4px; }
  .email-body { font-size: 12px; color: var(--muted); white-space: pre-wrap; }
  .draw {
    padding: 6px 8px; border-radius: 6px; background: var(--bg); margin-top: 6px;
    font-size: 12px; border: 1px solid var(--border);
  }
  .reason { font-style: italic; color: var(--muted); margin-top: 3px; font-size: 12px; }
  .persona-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
</style>
</head>
<body>
  <h1>Inspecteur de traces B3 — Clients Synthétiques</h1>
  <div class="sub" id="subtitle"></div>

  <div class="kpi-grid" id="kpis"></div>
  <div class="summary-table-wrap">
    <table id="seg-table"></table>
  </div>

  <div class="layout">
    <div class="panel">
      <div class="sidebar-head">
        <input id="search" class="search" type="text" placeholder="Rechercher ID, persona, canal..." />
        <div class="pills" id="filters"></div>
      </div>
      <div class="cust-list" id="cust-list"></div>
    </div>
    <div class="panel">
      <div class="detail" id="detail"></div>
    </div>
  </div>

<script id="trace-data" type="application/json">__TRACE_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('trace-data').textContent);
const ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"];
const FILTERS = ["Tous", "Men's only", "Women's only", "Both", "Achat prédit", "Uplift > 0", "Incohérence"];

let activeFilter = "Tous";
let selectedId = DATA.customers.length ? DATA.customers[0].customer_id : null;

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function pct(v) { return v == null || Number.isNaN(v) ? "—" : (v * 100).toFixed(1) + "%"; }
function signedPct(v) {
  if (v == null || Number.isNaN(v)) return "—";
  const s = (v * 100).toFixed(1) + "%";
  return v > 0 ? "+" + s : s;
}

document.getElementById("subtitle").textContent =
  `Modèle : ${DATA.meta.model_name} | Expérience : ${DATA.meta.experiment} | Prompt : ${DATA.meta.prompt_version} (${DATA.meta.prompt_mode}) | ${DATA.meta.traced_customers < DATA.meta.n_customers ? `${DATA.meta.n_customers} simulés (${DATA.meta.traced_customers} détaillés)` : `${DATA.meta.n_customers} clients`} | 100% hors-ligne`;

const kpiDefs = [
  ["Clients simulés", DATA.meta.n_customers],
  ["Tirages / bras", DATA.meta.n_samples],
  ["parse_ok", pct(DATA.meta.parse_ok_rate)],
  ["Latence moyenne", DATA.meta.mean_latency_ms.toFixed(0) + " ms"],
  ["Incohérences (buy>visit)", DATA.meta.inconsistencies],
  ["Visite No / Mens / Womens", `${pct(DATA.meta.arm_visit["No E-Mail"])} / ${pct(DATA.meta.arm_visit["Mens E-Mail"])} / ${pct(DATA.meta.arm_visit["Womens E-Mail"])}`],
  ["Achat No / Mens / Womens", `${pct(DATA.meta.arm_buy["No E-Mail"])} / ${pct(DATA.meta.arm_buy["Mens E-Mail"])} / ${pct(DATA.meta.arm_buy["Womens E-Mail"])}`],
];
document.getElementById("kpis").innerHTML = kpiDefs.map(([k, v]) =>
  `<div class="kpi"><div class="label">${esc(k)}</div><div class="value">${esc(v)}</div></div>`
).join("");

document.getElementById("seg-table").innerHTML = `
  <thead><tr>
    <th>Groupe d'achat passé</th><th>Clients</th>
    <th>Visite No</th><th>Visite Mens</th><th>Visite Womens</th>
    <th>Achat No</th><th>Achat Mens</th><th>Achat Womens</th>
  </tr></thead>
  <tbody>${DATA.group_summary.map(g => `<tr>
    <td><strong>${esc(g.group)}</strong></td><td>${g.n}</td>
    <td>${pct(g.visit["No E-Mail"])}</td><td>${pct(g.visit["Mens E-Mail"])}</td><td>${pct(g.visit["Womens E-Mail"])}</td>
    <td>${pct(g.buy["No E-Mail"])}</td><td>${pct(g.buy["Mens E-Mail"])}</td><td>${pct(g.buy["Womens E-Mail"])}</td>
  </tr>`).join("")}</tbody>
`;

function matchesFilter(c, q) {
  if (activeFilter === "Men's only" && c.group !== "Men's only") return false;
  if (activeFilter === "Women's only" && c.group !== "Women's only") return false;
  if (activeFilter === "Both" && c.group !== "Both") return false;
  if (activeFilter === "Achat prédit" && !c.has_buy) return false;
  if (activeFilter === "Uplift > 0" && !(c.effect_mens > 0 || c.effect_womens > 0 || c.effect_visit_mens > 0 || c.effect_visit_womens > 0)) return false;
  if (activeFilter === "Incohérence" && !c.has_inconsistency) return false;
  if (q) {
    const hay = `${c.customer_id} ${c.group} ${c.channel} ${c.zip_code} ${c.persona_text}`.toLowerCase();
    return hay.includes(q);
  }
  return true;
}

function renderFilters() {
  const el = document.getElementById("filters");
  el.innerHTML = FILTERS.map(f =>
    `<button class="pill ${f === activeFilter ? "active" : ""}" data-f="${esc(f)}">${esc(f)}</button>`
  ).join("");
  el.querySelectorAll(".pill").forEach(btn => {
    btn.onclick = () => { activeFilter = btn.dataset.f; renderFilters(); renderList(); };
  });
}

function renderList() {
  const q = document.getElementById("search").value.trim().toLowerCase();
  const filtered = DATA.customers.filter(c => matchesFilter(c, q));
  const listEl = document.getElementById("cust-list");
  if (!filtered.length) {
    listEl.innerHTML = `<div style="padding:14px;color:var(--muted)">Aucun client ne correspond.</div>`;
    return;
  }
  if (!filtered.some(c => c.customer_id === selectedId)) selectedId = filtered[0].customer_id;
  listEl.innerHTML = filtered.map(c => {
    const badges = [];
    if (c.has_inconsistency) badges.push(`<span class="badge bad">buy&gt;visit</span>`);
    else if (c.has_buy) badges.push(`<span class="badge ok">achat</span>`);
    if (c.best_email !== "none") badges.push(`<span class="badge">${esc(c.best_email)}</span>`);
    return `<div class="cust-item ${c.customer_id === selectedId ? "selected" : ""}" data-id="${c.customer_id}">
      <div>
        <div class="cust-id">#${c.customer_id}</div>
        <div class="cust-meta">${esc(c.group)} · ${esc(c.channel)} · $${c.history.toFixed(0)} · ${c.recency}m</div>
      </div>
      <div style="display:flex;gap:4px;flex-wrap:wrap;justify-content:flex-end">${badges.join("")}</div>
    </div>`;
  }).join("");
  listEl.querySelectorAll(".cust-item").forEach(item => {
    item.onclick = () => { selectedId = Number(item.dataset.id); renderList(); renderDetail(); };
  });
  renderDetail();
}

function renderDetail() {
  const c = DATA.customers.find(x => x.customer_id === selectedId);
  const el = document.getElementById("detail");
  if (!c) { el.innerHTML = ""; return; }
  el.innerHTML = `
    <div class="step">
      <div class="step-title">Étape 1 — Profil CSV brut (sans outcome)</div>
      <div class="grid-kv">
        <div class="kv"><div class="k">customer_id</div><div class="v">${c.customer_id}</div></div>
        <div class="kv"><div class="k">Groupe passé</div><div class="v">${esc(c.group)}</div></div>
        <div class="kv"><div class="k">recency</div><div class="v">${c.recency} mois</div></div>
        <div class="kv"><div class="k">history</div><div class="v">$${c.history.toFixed(2)}</div></div>
        <div class="kv"><div class="k">mens / womens</div><div class="v">${c.mens} / ${c.womens}</div></div>
        <div class="kv"><div class="k">zip_code</div><div class="v">${esc(c.zip_code)}</div></div>
        <div class="kv"><div class="k">newbie</div><div class="v">${c.newbie}</div></div>
        <div class="kv"><div class="k">channel</div><div class="v">${esc(c.channel)}</div></div>
      </div>
    </div>

    <div class="step">
      <div class="step-title">Étape 2 — Population Agent (Persona ${esc(DATA.meta.prompt_mode)} · parse_ok=${c.persona_parse_ok ? "true" : "false"} · ${c.persona_latency_ms.toFixed(0)} ms)</div>
      <div class="persona-box">${esc(c.persona_text)}</div>
    </div>

    <div class="step">
      <div class="step-title">Étape 3 — Outil render_email (E-mails présentés, version ${esc(DATA.meta.prompt_version)})</div>
      <div class="arms-grid">${ARMS.map(arm => {
        const em = DATA.emails[arm];
        return `<div class="arm-card">
          <h4>${esc(arm)}</h4>
          ${em.subject ? `<div class="email-subj">${esc(em.subject)}</div>` : `<div class="email-subj">Aucun e-mail envoyé</div>`}
          <div class="email-body">${esc(em.body)}</div>
        </div>`;
      }).join("")}</div>
    </div>

    <div class="step">
      <div class="step-title">Étape 4 — Customer Agent (Tirages individuels bruts & raisons)</div>
      <div class="arms-grid">${ARMS.map(arm => {
        const draws = c.draws[arm] || [];
        return `<div class="arm-card">
          <h4>${esc(arm)}</h4>
          ${draws.map(d => {
            const flag = !d.parse_ok
              ? `<span class="badge warn">parse_fail</span>`
              : (d.pred_conversion === 1 && d.pred_visit === 0 ? `<span class="badge bad">buy&gt;visit</span>` : `<span class="badge ok">ok</span>`);
            return `<div class="draw">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <strong>s${d.sample_id}</strong> ${flag}
              </div>
              <div>visit=<strong>${d.pred_visit ?? "null"}</strong> · buy=<strong>${d.pred_conversion ?? "null"}</strong> · ${d.latency_ms.toFixed(0)} ms</div>
              ${d.reason ? `<div class="reason">"${esc(d.reason)}"</div>` : ""}
            </div>`;
          }).join("")}
        </div>`;
      }).join("")}</div>
    </div>

    <div class="step">
      <div class="step-title">Étape 5 — Agrégation & Uplift prédit (pont vers Student A)</div>
      <table>
        <thead><tr><th>Bras</th><th>p_visit</th><th>p_buy</th><th>Uplift visite vs No E-Mail</th><th>Uplift achat vs No E-Mail</th></tr></thead>
        <tbody>${ARMS.map(arm => {
          const s = c.agg[arm];
          return `<tr>
            <td><strong>${esc(arm)}</strong></td>
            <td>${pct(s.p_visit)}</td>
            <td>${pct(s.p_buy)}</td>
            <td>${arm === "No E-Mail" ? "—" : signedPct(s.p_visit - c.agg["No E-Mail"].p_visit)}</td>
            <td>${arm === "No E-Mail" ? "—" : signedPct(s.p_buy - c.agg["No E-Mail"].p_buy)}</td>
          </tr>`;
        }).join("")}</tbody>
      </table>
      <div style="margin-top:8px;font-size:13px">
        Meilleur bras (achat, puis visite en cas d'égalité) : <strong>${esc(c.best_email)}</strong>
      </div>
    </div>
  `;
}

document.getElementById("search").oninput = renderList;
renderFilters();
renderList();
</script>
</body>
</html>
"""


def _safe_mean(series: pd.Series) -> float | None:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else None


def generate_inspector_html(
    profiles_df: pd.DataFrame,
    personas: Mapping[int, PersonaRecord],
    predictions_df: pd.DataFrame,
    reasons: Mapping[tuple[int, str, int], str],
    output_path: Path,
    prompt_version: str = "v1",
    max_customers: int | None = None,
) -> Path:
    valid_df = predictions_df[predictions_df["parse_ok"].astype(bool)].copy()
    group_map = {int(r["customer_id"]): purchase_group(r) for r in profiles_df.to_dict(orient="records")}
    valid_df["_group"] = valid_df["customer_id"].map(group_map)

    emails_payload = {}
    for arm in _ARMS:
        rendered = render_email(arm, version=prompt_version)
        emails_payload[arm] = {
            "has_email": rendered.has_email,
            "subject": rendered.subject,
            "body": rendered.body,
        }

    arm_visit = {
        arm: _safe_mean(valid_df.loc[valid_df["treatment"] == arm, "pred_visit"]) for arm in _ARMS
    }
    arm_buy = {
        arm: _safe_mean(valid_df.loc[valid_df["treatment"] == arm, "pred_conversion"]) for arm in _ARMS
    }

    group_summary = []
    for grp in ["Men's only", "Women's only", "Both"]:
        sub = valid_df[valid_df["_group"] == grp]
        n_grp = sum(1 for g in group_map.values() if g == grp)
        group_summary.append(
            {
                "group": grp,
                "n": n_grp,
                "visit": {arm: _safe_mean(sub.loc[sub["treatment"] == arm, "pred_visit"]) for arm in _ARMS},
                "buy": {arm: _safe_mean(sub.loc[sub["treatment"] == arm, "pred_conversion"]) for arm in _ARMS},
            }
        )

    inconsistencies = int(
        ((valid_df["pred_conversion"] == 1) & (valid_df["pred_visit"] == 0)).sum()
    )

    preds_by_cid: dict[int, list[dict[str, Any]]] = {}
    for row in predictions_df.to_dict(orient="records"):
        preds_by_cid.setdefault(int(row["customer_id"]), []).append(row)

    customers_payload = []
    profiles_to_trace = (
        profiles_df.head(max_customers) if max_customers is not None else profiles_df
    )
    for rec in profiles_to_trace.to_dict(orient="records"):
        cid = int(rec["customer_id"])
        p_rec = personas[cid]
        c_rows = preds_by_cid.get(cid, [])
        draws: dict[str, list[dict[str, Any]]] = {arm: [] for arm in _ARMS}
        agg: dict[str, dict[str, float | None]] = {}
        has_buy = False
        has_inconsistency = False

        for arm in _ARMS:
            arm_rows = sorted(
                (r for r in c_rows if r["treatment"] == arm),
                key=lambda r: int(r["sample_id"]),
            )
            ok_visits = []
            ok_buys = []
            for r in arm_rows:
                pv = None if pd.isna(r["pred_visit"]) else int(r["pred_visit"])
                pc = None if pd.isna(r["pred_conversion"]) else int(r["pred_conversion"])
                ok = bool(r["parse_ok"])
                if ok and pv is not None and pc is not None:
                    ok_visits.append(pv)
                    ok_buys.append(pc)
                    if pc == 1:
                        has_buy = True
                    if pc == 1 and pv == 0:
                        has_inconsistency = True
                draws[arm].append(
                    {
                        "sample_id": int(r["sample_id"]),
                        "pred_visit": pv,
                        "pred_conversion": pc,
                        "parse_ok": ok,
                        "latency_ms": float(r["latency_ms"]) if pd.notna(r["latency_ms"]) else 0.0,
                        "reason": reasons.get((cid, arm, int(r["sample_id"]))),
                    }
                )
            agg[arm] = {
                "p_visit": sum(ok_visits) / len(ok_visits) if ok_visits else None,
                "p_buy": sum(ok_buys) / len(ok_buys) if ok_buys else None,
            }

        base_buy = agg["No E-Mail"]["p_buy"] or 0.0
        base_visit = agg["No E-Mail"]["p_visit"] or 0.0
        eff_mens = (agg["Mens E-Mail"]["p_buy"] or 0.0) - base_buy
        eff_womens = (agg["Womens E-Mail"]["p_buy"] or 0.0) - base_buy
        eff_v_mens = (agg["Mens E-Mail"]["p_visit"] or 0.0) - base_visit
        eff_v_womens = (agg["Womens E-Mail"]["p_visit"] or 0.0) - base_visit

        if eff_mens > eff_womens and eff_mens > 0:
            best_email = "mens_email"
        elif eff_womens > eff_mens and eff_womens > 0:
            best_email = "womens_email"
        elif eff_v_mens > eff_v_womens and eff_v_mens > 0:
            best_email = "mens_email (visite)"
        elif eff_v_womens > eff_v_mens and eff_v_womens > 0:
            best_email = "womens_email (visite)"
        else:
            best_email = "none"

        customers_payload.append(
            {
                "customer_id": cid,
                "group": purchase_group(rec),
                "recency": int(rec["recency"]),
                "history": float(rec["history"]),
                "mens": int(rec["mens"]),
                "womens": int(rec["womens"]),
                "zip_code": str(rec["zip_code"]),
                "newbie": int(rec["newbie"]),
                "channel": str(rec["channel"]),
                "persona_text": p_rec.persona_text,
                "persona_parse_ok": bool(p_rec.parse_ok),
                "persona_latency_ms": float(p_rec.latency_ms),
                "draws": draws,
                "agg": agg,
                "effect_mens": eff_mens,
                "effect_womens": eff_womens,
                "effect_visit_mens": eff_v_mens,
                "effect_visit_womens": eff_v_womens,
                "has_buy": has_buy,
                "has_inconsistency": has_inconsistency,
                "best_email": best_email,
            }
        )

    payload = {
        "meta": {
            "model_name": str(predictions_df["model_name"].iloc[0]),
            "experiment": str(predictions_df["experiment"].iloc[0]),
            "prompt_version": prompt_version,
            "prompt_mode": str(predictions_df["prompt_mode"].iloc[0]),
            "n_customers": len(profiles_df),
            "traced_customers": len(customers_payload),
            "n_samples": int(predictions_df["sample_id"].nunique()),
            "parse_ok_rate": float(predictions_df["parse_ok"].astype(bool).mean()),
            "mean_latency_ms": float(pd.to_numeric(predictions_df["latency_ms"], errors="coerce").mean()),
            "inconsistencies": inconsistencies,
            "arm_visit": arm_visit,
            "arm_buy": arm_buy,
        },
        "group_summary": group_summary,
        "emails": emails_payload,
        "customers": customers_payload,
    }

    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__TRACE_DATA__", safe_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
