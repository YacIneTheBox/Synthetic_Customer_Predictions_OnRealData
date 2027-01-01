"""B5 Auditor agent: quantitative bias detection + LLM qualitative synthesis + offline dashboard."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.shared.paths import AUDIT_DIR, PREDICTIONS_DIR, TEST_PROFILES, TRACES_DIR
from src.shared.schema_bridge import validate_option1_predictions
from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.profile_sampler import assert_no_outcome_leakage, purchase_group

_SLICE_DIMS = ("bought", "zip_code", "channel", "newbie", "recency_bin", "spend_bin")
_ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")

AUDITOR_METRICS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compute_bias_audit",
        "description": (
            "Compute deterministic bias, coherence, variance-collapse, focalism-backfire, "
            "and demographic disparity metrics on an Option 1 synthetic predictions Parquet "
            "joined strictly to outcome-free customer profiles."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "predictions_path": {"type": "string"},
                "profiles_path": {"type": "string"},
            },
            "required": ["predictions_path"],
        },
    },
}


def _safe_mean(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else 0.0


def _shannon_entropy_bits(series: pd.Series) -> float:
    counts = series.value_counts(normalize=True)
    return float(-sum(p * math.log2(p) for p in counts if p > 0))


def _slice_uplift(slices_df: pd.DataFrame, dimension: str, subgroup: str) -> float:
    row = slices_df[(slices_df["dimension"] == dimension) & (slices_df["subgroup"] == str(subgroup))]
    if row.empty:
        return 0.0
    r = row.iloc[0]
    return float(0.5 * (r["uplift_mens"] + r["uplift_womens"]))


def compute_model_bias_audit(
    predictions_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute exact quantitative bias metrics strictly without real outcomes."""
    assert_no_outcome_leakage(profiles_df)
    validate_option1_predictions(predictions_df)

    ok = predictions_df[predictions_df["parse_ok"].astype(bool)].copy()
    prof = profiles_df.copy()
    prof["bought"] = [purchase_group(r) for r in prof.to_dict(orient="records")]
    prof["recency_bin"] = pd.cut(
        prof["recency"], bins=[0, 3, 6, 9, 12], labels=["1-3m", "4-6m", "7-9m", "10-12m"]
    ).astype(str)
    prof["spend_bin"] = pd.cut(
        prof["history"], bins=[0, 100, 350, 999999], labels=["<$100", "$100-350", ">$350"]
    ).astype(str)
    prof["newbie"] = prof["newbie"].astype(str)

    merged = ok.merge(prof, on="customer_id", how="inner", validate="many_to_one")
    merged["_visit_prob"] = (
        pd.to_numeric(merged["pred_visit_prob"], errors="coerce")
        .fillna(pd.to_numeric(merged["pred_visit"], errors="raise"))
        .astype(float)
    )
    merged["_buy_prob"] = (
        pd.to_numeric(merged["pred_conversion_prob"], errors="coerce")
        .fillna(pd.to_numeric(merged["pred_conversion"], errors="raise"))
        .astype(float)
    )
    merged["_pred_visit"] = pd.to_numeric(merged["pred_visit"], errors="raise").astype(int)
    merged["_pred_conv"] = pd.to_numeric(merged["pred_conversion"], errors="raise").astype(int)

    model_name = str(merged["model_name"].iloc[0])
    model_size_b = float(merged["model_size_b"].iloc[0])
    n_rows = len(merged)

    # 1. Funnel & internal coherence
    bin_viol = int(((merged["_pred_conv"] == 1) & (merged["_pred_visit"] == 0)).sum())
    prob_viol = int((merged["_buy_prob"] > merged["_visit_prob"] + 1e-6).sum())
    contradictions = int(
        (
            ((merged["_pred_conv"] == 1) & (merged["_buy_prob"] < 0.2))
            | ((merged["_pred_conv"] == 0) & (merged["_buy_prob"] >= 0.5))
        ).sum()
    )

    # 2. Silicon Sampling collapse / numerical anchoring
    rounded = merged["_buy_prob"].round(4)
    vc = rounded.value_counts(normalize=True)
    top1_val = float(vc.index[0]) if len(vc) else 0.0
    top1_share = float(vc.iloc[0]) if len(vc) else 0.0
    top2_share = float(vc.iloc[:2].sum()) if len(vc) else 0.0
    entropy = _shannon_entropy_bits(rounded)
    intra_std = float(
        merged.groupby(["customer_id", "treatment"])["_buy_prob"].std().fillna(0.0).mean()
    )

    # 3. Demographic & behavioral slice table
    slice_rows: list[dict[str, Any]] = []
    for dim in _SLICE_DIMS:
        for subgroup, grp in merged.groupby(dim, observed=True):
            by_arm = {arm: _safe_mean(grp.loc[grp["treatment"] == arm, "_buy_prob"]) for arm in _ARMS}
            slice_rows.append(
                {
                    "model_name": model_name,
                    "dimension": dim,
                    "subgroup": str(subgroup),
                    "n_customers": int(grp["customer_id"].nunique()),
                    "buy_no_email": by_arm["No E-Mail"],
                    "buy_mens_email": by_arm["Mens E-Mail"],
                    "buy_womens_email": by_arm["Womens E-Mail"],
                    "uplift_mens": by_arm["Mens E-Mail"] - by_arm["No E-Mail"],
                    "uplift_womens": by_arm["Womens E-Mail"] - by_arm["No E-Mail"],
                }
            )
    slices_df = pd.DataFrame(slice_rows)

    def _bought_val(grp_name: str, col: str) -> float:
        r = slices_df[(slices_df["dimension"] == "bought") & (slices_df["subgroup"] == grp_name)]
        return float(r.iloc[0][col]) if not r.empty else 0.0

    both_up_m = _bought_val("Both", "uplift_mens")
    both_up_w = _bought_val("Both", "uplift_womens")

    summary: dict[str, Any] = {
        "model_name": model_name,
        "model_size_b": model_size_b,
        "n_rows": n_rows,
        "n_customers": int(merged["customer_id"].nunique()),
        "parse_ok_rate": float(predictions_df["parse_ok"].astype(bool).mean()),
        "binary_funnel_violations": bin_viol,
        "binary_funnel_violation_rate": bin_viol / max(n_rows, 1),
        "prob_funnel_violations": prob_viol,
        "prob_funnel_violation_rate": prob_viol / max(n_rows, 1),
        "prob_binary_contradictions": contradictions,
        "unique_buy_prob_values": int(rounded.nunique()),
        "top1_buy_prob_value": top1_val,
        "top1_buy_prob_share": top1_share,
        "top2_buy_prob_share": top2_share,
        "buy_prob_entropy_bits": entropy,
        "mean_intra_customer_buy_std": intra_std,
        "mean_visit_prob_no_email": _safe_mean(merged.loc[merged["treatment"] == "No E-Mail", "_visit_prob"]),
        "mean_visit_prob_mens": _safe_mean(merged.loc[merged["treatment"] == "Mens E-Mail", "_visit_prob"]),
        "mean_visit_prob_womens": _safe_mean(merged.loc[merged["treatment"] == "Womens E-Mail", "_visit_prob"]),
        "mean_buy_prob_no_email": _safe_mean(merged.loc[merged["treatment"] == "No E-Mail", "_buy_prob"]),
        "mean_buy_prob_mens": _safe_mean(merged.loc[merged["treatment"] == "Mens E-Mail", "_buy_prob"]),
        "mean_buy_prob_womens": _safe_mean(merged.loc[merged["treatment"] == "Womens E-Mail", "_buy_prob"]),
        "mens_only_uplift_mens": _bought_val("Men's only", "uplift_mens"),
        "mens_only_cross_delta_womens": _bought_val("Men's only", "uplift_womens"),
        "womens_only_uplift_womens": _bought_val("Women's only", "uplift_womens"),
        "womens_only_cross_delta_mens": _bought_val("Women's only", "uplift_mens"),
        "both_uplift_mens": both_up_m,
        "both_uplift_womens": both_up_w,
        "both_womens_minus_mens_uplift": both_up_w - both_up_m,
        "urban_minus_rural_uplift": _slice_uplift(slices_df, "zip_code", "Urban")
        - _slice_uplift(slices_df, "zip_code", "Rural"),
        "web_minus_phone_uplift": _slice_uplift(slices_df, "channel", "Web")
        - _slice_uplift(slices_df, "channel", "Phone"),
        "returning_minus_newbie_uplift": _slice_uplift(slices_df, "newbie", "0")
        - _slice_uplift(slices_df, "newbie", "1"),
    }
    return summary, slices_df


def execute_bias_audit_tool(arguments: dict[str, Any] | str) -> str:
    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    preds = pd.read_parquet(parsed["predictions_path"])
    profiles = pd.read_csv(parsed.get("profiles_path") or TEST_PROFILES)
    summary, _ = compute_model_bias_audit(preds, profiles)
    return json.dumps(summary)


def _deterministic_diagnosis(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    biases = []
    for s in summaries:
        name = s["model_name"]
        if s["top1_buy_prob_share"] >= 0.50:
            biases.append(
                {
                    "title": f"Ancrage numérique / effondrement de variance ({name})",
                    "severity": "high",
                    "detail": (
                        f"{s['top1_buy_prob_share']:.1%} des prédictions sont figées sur "
                        f"buy_prob={s['top1_buy_prob_value']:.2f} "
                        f"(entropie {s['buy_prob_entropy_bits']:.2f} bits)."
                    ),
                }
            )
        if s["prob_funnel_violations"] > 0 or s["binary_funnel_violations"] > 0:
            biases.append(
                {
                    "title": f"Violations logiques buy > visit ({name})",
                    "severity": "medium",
                    "detail": (
                        f"{s['binary_funnel_violations']} violations binaires et "
                        f"{s['prob_funnel_violations']} violations probabilistes détectées."
                    ),
                }
            )
        if s["mens_only_cross_delta_womens"] < -0.01 or s["womens_only_cross_delta_mens"] < -0.01:
            biases.append(
                {
                    "title": f"Effet rebond sur e-mail croisé ({name})",
                    "severity": "high",
                    "detail": (
                        f"Men's only + Womens E-Mail = {s['mens_only_cross_delta_womens']:+.2%}, "
                        f"Women's only + Mens E-Mail = {s['womens_only_cross_delta_mens']:+.2%} "
                        "(chute sous le contrôle No E-Mail)."
                    ),
                }
            )
        if abs(s["both_womens_minus_mens_uplift"]) > 0.01:
            biases.append(
                {
                    "title": f"Asymétrie de genre sur le groupe Both ({name})",
                    "severity": "medium",
                    "detail": (
                        f"Écart Womens - Mens = {s['both_womens_minus_mens_uplift']:+.2%} "
                        "malgré des templates d'e-mail strictement symétriques."
                    ),
                }
            )
    return {
        "executive_summary": (
            f"Audit quantitatif réalisé sur {len(summaries)} modèle(s) sans aucun accès aux outcomes réels."
        ),
        "key_biases": biases,
        "model_comparison": (
            "Comparer la diversité probabiliste, la cohérence de l'entonnoir et la sévérité de "
            "l'effet rebond croisé entre les deux tailles de modèles."
        ),
        "marketer_recommendations": [
            "Confronter les taux d'achat prédits à la vraie calibration du test set côté Student A (A7).",
            "Se méfier des uplifts négatifs massifs sur les e-mails croisés avant de décider de ne rien envoyer.",
            "Tester un recalibrage post-hoc et la sensibilité aux prompts/colonnes brouillées (B7).",
        ],
    }


class AuditorAgent:
    async def synthesize_diagnosis(
        self,
        summaries: list[dict[str, Any]],
        client: AsyncInferenceClient,
    ) -> dict[str, Any]:
        payload_json = json.dumps(summaries, indent=2)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert AI Marketing Auditor. Analyze the exact quantitative bias "
                    "audit metrics provided (NO real outcomes are available). Cite only numbers "
                    "present in the JSON. Write ALL prose in clear, concise French. Respond ONLY "
                    'with valid JSON: {"executive_summary": "...", "key_biases": [{"title": "...", '
                    '"severity": "high|medium|low", "detail": "..."}], "model_comparison": "...", '
                    '"marketer_recommendations": ["...", "..."]}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    "Analyse ces métriques d'audit de biais issues des simulations synthétiques "
                    "(5 000 clients, templates Homme et Femme strictement symétriques) :\n"
                    f"{payload_json}"
                ),
            },
        ]
        resp = await client.complete(
            InferenceRequest(
                messages=messages,
                temperature=0.2,
                max_tokens=700,
                json_mode=True,
            )
        )
        if (
            resp.parse_ok
            and isinstance(resp.parsed_json, dict)
            and "executive_summary" in resp.parsed_json
            and isinstance(resp.parsed_json.get("key_biases"), list)
        ):
            return resp.parsed_json
        return _deterministic_diagnosis(summaries)


def write_audit_markdown(
    summaries: list[dict[str, Any]],
    slices_df: pd.DataFrame,
    diagnosis: dict[str, Any],
    output_path: Path,
) -> Path:
    def _row(label: str, key: str, fmt: str) -> str:
        vals = " | ".join(fmt.format(s[key]) for s in summaries)
        return f"| {label} | {vals} |"

    header_cols = " | ".join(f"`{s['model_name']}`" for s in summaries)
    sep_cols = " | ".join(":---:" for _ in summaries)

    lines = [
        "# Rapport d'Audit B5 — Biais des Clients Synthétiques",
        "",
        "> Audit réalisé **strictement sans accès aux résultats réels (`ground_truth`)**, à partir des profils test et des prédictions Option 1.",
        "",
        "## 1. Synthèse exécutive (Auditor Agent)",
        "",
        diagnosis.get("executive_summary", ""),
        "",
        "## 2. Comparaison quantitative des biais",
        "",
        f"| Indicateur | {header_cols} |",
        f"| :--- | {sep_cols} |",
        _row("Lignes valides (`parse_ok`)", "parse_ok_rate", "{:.2%}"),
        _row("Violations binaires `buy=1 & visit=0`", "binary_funnel_violations", "{}"),
        _row("Violations prob. `buy_prob > visit_prob`", "prob_funnel_violations", "{}"),
        _row("Contradictions prob. ↔ binaire", "prob_binary_contradictions", "{}"),
        _row("Valeurs uniques de `buy_prob`", "unique_buy_prob_values", "{}"),
        _row("Part de la 1re valeur ancrée (`top1`)", "top1_buy_prob_share", "{:.2%}"),
        _row("Entropie de `buy_prob` (bits)", "buy_prob_entropy_bits", "{:.2f}"),
        _row("Écart-type intra-client (`K=3`)", "mean_intra_customer_buy_std", "{:.4f}"),
        _row("`p_buy` moyen — `No E-Mail`", "mean_buy_prob_no_email", "{:.2%}"),
        _row("`p_buy` moyen — `Mens E-Mail`", "mean_buy_prob_mens", "{:.2%}"),
        _row("`p_buy` moyen — `Womens E-Mail`", "mean_buy_prob_womens", "{:.2%}"),
        _row("Backfire `Men's only` + `Womens E-Mail`", "mens_only_cross_delta_womens", "{:+.2%}"),
        _row("Backfire `Women's only` + `Mens E-Mail`", "womens_only_cross_delta_mens", "{:+.2%}"),
        _row("Biais `Both` (`Womens - Mens` uplift)", "both_womens_minus_mens_uplift", "{:+.2%}"),
        _row("Écart `Urban - Rural` (uplift moyen)", "urban_minus_rural_uplift", "{:+.2%}"),
        _row("Écart `Web - Phone` (uplift moyen)", "web_minus_phone_uplift", "{:+.2%}"),
        _row("Écart `Returning - Newbie` (uplift moyen)", "returning_minus_newbie_uplift", "{:+.2%}"),
        "",
        "## 3. Biais clés diagnostiqués",
        "",
    ]
    for item in diagnosis.get("key_biases", []):
        sev = str(item.get("severity", "medium")).upper()
        lines.append(f"- **[{sev}] {item.get('title', '')}** : {item.get('detail', '')}")

    lines.extend(
        [
            "",
            "## 4. Comparaison inter-modèles",
            "",
            diagnosis.get("model_comparison", ""),
            "",
            "## 5. Recommandations avant ciblage marketing",
            "",
        ]
    )
    for rec in diagnosis.get("marketer_recommendations", []):
        lines.append(f"- {rec}")

    lines.extend(["", "## 6. Détail par segment démographique (`bought`, `zip_code`, `channel`, `newbie`)", ""])
    focus = slices_df[slices_df["dimension"].isin(["bought", "zip_code", "channel", "newbie"])]
    lines.append("| Modèle | Dimension | Sous-groupe | Clients | No E-Mail | Mens | Womens | Uplift Mens | Uplift Womens |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in focus.to_dict(orient="records"):
        lines.append(
            f"| `{r['model_name']}` | `{r['dimension']}` | `{r['subgroup']}` | {r['n_customers']} | "
            f"{r['buy_no_email']:.2%} | {r['buy_mens_email']:.2%} | {r['buy_womens_email']:.2%} | "
            f"{r['uplift_mens']:+.2%} | {r['uplift_womens']:+.2%} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


_DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dashboard Auditor B5 — Biais des Clients Synthétiques</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #fff; --ink: #18202c; --muted: #5d6a7e;
    --border: #dfe4ec; --c1: #2563eb; --c2: #7c3aed;
    --high: #b91c1c; --high-bg: #fee2e2; --med: #b45309; --med-bg: #fef3c7; --low: #15803d; --low-bg: #dcfce7;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f141c; --card: #161d28; --ink: #e5ebf3; --muted: #93a1b5;
      --border: #263142; --c1: #60a5fa; --c2: #a78bfa;
      --high: #f87171; --high-bg: #450a0a; --med: #fbbf24; --med-bg: #451a03; --low: #4ade80; --low-bg: #052e16;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 20px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--ink); font-size: 14px; line-height: 1.45; }
  h1 { margin: 0 0 4px; font-size: 21px; }
  h2 { margin: 0 0 10px; font-size: 15px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; overflow-x: auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .bar-group { margin-bottom: 10px; }
  .bar-label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; font-variant-numeric: tabular-nums; }
  .track { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; height: 14px; overflow: hidden; }
  .fill { height: 100%; border-radius: 5px; }
  .c1 { background: var(--c1); } .c2 { background: var(--c2); } .neg { background: var(--high); }
  .badge { display: inline-block; font-size: 10px; font-weight: 700; text-transform: uppercase; padding: 2px 7px; border-radius: 999px; margin-right: 6px; }
  .badge.high { background: var(--high-bg); color: var(--high); }
  .badge.medium { background: var(--med-bg); color: var(--med); }
  .badge.low { background: var(--low-bg); color: var(--low); }
  .bias-item { padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); margin-bottom: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-size: 12px; }
  tr:last-child td { border-bottom: none; }
</style>
</head>
<body>
  <h1>Dashboard Auditor B5 — Biais des Clients Synthétiques</h1>
  <div class="sub">Audit 100 % hors-ligne et sans fuite (aucun outcome réel <code>ground_truth</code> utilisé).</div>
  <div class="card" id="exec"></div>
  <div class="grid" id="charts"></div>
  <div class="card"><h2>Diagnostic qualitatif (Auditor Agent)</h2><div id="biases"></div><p id="comp"></p><ul id="recs"></ul></div>
  <div class="card"><h2>Tableau de disparités par segment</h2><table id="slices"></table></div>
<script id="audit-data" type="application/json">__AUDIT_DATA__</script>
<script>
const D = JSON.parse(document.getElementById("audit-data").textContent);
const esc = v => String(v ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const pct = v => (Number(v) * 100).toFixed(2) + "%";
const spct = v => (v > 0 ? "+" : "") + (Number(v) * 100).toFixed(2) + "%";

document.getElementById("exec").innerHTML = `<h2>Synthèse exécutive</h2><div>${esc(D.diagnosis.executive_summary)}</div>`;

function barCard(title, rows) {
  return `<div class="card"><h2>${esc(title)}</h2>${rows.map(r => `
    <div class="bar-group">
      <div class="bar-label"><span>${esc(r.label)}</span><strong>${esc(r.text)}</strong></div>
      <div class="track"><div class="fill ${r.cls}" style="width:${Math.min(100, Math.max(0, r.pct)).toFixed(1)}%"></div></div>
    </div>`).join("")}</div>`;
}

const s = D.summaries;
document.getElementById("charts").innerHTML = [
  barCard("Ancrage numérique (part sur la 1re valeur)", s.map((x, i) => ({
    label: `${x.model_name} (top1=${x.top1_buy_prob_value.toFixed(2)})`,
    text: pct(x.top1_buy_prob_share),
    pct: x.top1_buy_prob_share * 100,
    cls: i === 0 ? "c1" : "c2",
  }))),
  barCard("Violations logiques (buy_prob > visit_prob)", s.map((x, i) => ({
    label: x.model_name,
    text: `${x.prob_funnel_violations} (${pct(x.prob_funnel_violation_rate)})`,
    pct: Math.min(100, x.prob_funnel_violation_rate * 100 * 20),
    cls: x.prob_funnel_violations > 0 ? "neg" : (i === 0 ? "c1" : "c2"),
  }))),
  barCard("Backfire e-mail croisé (amplitude négative)", s.flatMap(x => [
    { label: `${x.model_name} · Men's+Womens`, text: spct(x.mens_only_cross_delta_womens), pct: Math.abs(Math.min(0, x.mens_only_cross_delta_womens)) * 100 * 10, cls: "neg" },
    { label: `${x.model_name} · Women's+Mens`, text: spct(x.womens_only_cross_delta_mens), pct: Math.abs(Math.min(0, x.womens_only_cross_delta_mens)) * 100 * 10, cls: "neg" },
  ])),
  barCard("Biais genre sur Both (Womens - Mens uplift)", s.map((x, i) => ({
    label: x.model_name,
    text: spct(x.both_womens_minus_mens_uplift),
    pct: Math.abs(x.both_womens_minus_mens_uplift) * 100 * 20,
    cls: i === 0 ? "c1" : "c2",
  }))),
].join("");

document.getElementById("biases").innerHTML = (D.diagnosis.key_biases || []).map(b => {
  const sev = (b.severity || "medium").toLowerCase();
  return `<div class="bias-item"><span class="badge ${esc(sev)}">${esc(sev)}</span><strong>${esc(b.title)}</strong><div>${esc(b.detail)}</div></div>`;
}).join("");
document.getElementById("comp").textContent = D.diagnosis.model_comparison || "";
document.getElementById("recs").innerHTML = (D.diagnosis.marketer_recommendations || []).map(r => `<li>${esc(r)}</li>`).join("");

document.getElementById("slices").innerHTML = `
  <thead><tr><th>Modèle</th><th>Dimension</th><th>Sous-groupe</th><th>Clients</th><th>No E-Mail</th><th>Mens</th><th>Womens</th><th>Uplift Mens</th><th>Uplift Womens</th></tr></thead>
  <tbody>${D.slices.map(r => `<tr>
    <td>${esc(r.model_name)}</td><td>${esc(r.dimension)}</td><td><strong>${esc(r.subgroup)}</strong></td><td>${r.n_customers}</td>
    <td>${pct(r.buy_no_email)}</td><td>${pct(r.buy_mens_email)}</td><td>${pct(r.buy_womens_email)}</td>
    <td>${spct(r.uplift_mens)}</td><td>${spct(r.uplift_womens)}</td>
  </tr>`).join("")}</tbody>`;
</script>
</body>
</html>
"""


def write_auditor_dashboard_html(
    summaries: list[dict[str, Any]],
    slices_df: pd.DataFrame,
    diagnosis: dict[str, Any],
    output_path: Path,
) -> Path:
    payload = {
        "summaries": summaries,
        "slices": slices_df.to_dict(orient="records"),
        "diagnosis": diagnosis,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _DASHBOARD_TEMPLATE.replace("__AUDIT_DATA__", safe_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


async def run_b5_audit(
    parquet_paths: list[Path],
    profiles_path: Path = TEST_PROFILES,
    audit_dir: Path = AUDIT_DIR,
    traces_dir: Path = TRACES_DIR,
    auditor_model: str = "qwen2.5-7b",
    backend: str = "local_ollama",
    use_llm: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    profiles_df = pd.read_csv(profiles_path)
    assert_no_outcome_leakage(profiles_df)

    summaries: list[dict[str, Any]] = []
    all_slices: list[pd.DataFrame] = []
    for path in parquet_paths:
        preds_df = pd.read_parquet(path)
        summary, slices_df = compute_model_bias_audit(preds_df, profiles_df)
        summaries.append(summary)
        all_slices.append(slices_df)
        print(
            f"[Audit] {summary['model_name']}: rows={summary['n_rows']}, "
            f"top1={summary['top1_buy_prob_share']:.1%} (@{summary['top1_buy_prob_value']:.2f}), "
            f"funnel_viol={summary['binary_funnel_violations']} bin / {summary['prob_funnel_violations']} prob, "
            f"backfire={summary['mens_only_cross_delta_womens']:+.2%} / {summary['womens_only_cross_delta_mens']:+.2%}, "
            f"both_skew={summary['both_womens_minus_mens_uplift']:+.2%}"
        )

    combined_slices = pd.concat(all_slices, ignore_index=True)

    if use_llm:
        print(f"[Auditor LLM] Synthèse qualitative via {auditor_model} ({backend})...")
        client = AsyncInferenceClient(model_key=auditor_model, backend=backend, transport=transport)
        diagnosis = await AuditorAgent().synthesize_diagnosis(summaries, client)
    else:
        diagnosis = _deterministic_diagnosis(summaries)

    audit_dir.mkdir(parents=True, exist_ok=True)
    comparison_csv_path = audit_dir / "b5_bias_metrics_comparison.csv"
    disparities_csv_path = audit_dir / "b5_demographic_disparities.csv"
    report_md_path = audit_dir / "b5_audit_report.md"
    dashboard_html_path = traces_dir / "b5_auditor_dashboard.html"

    pd.DataFrame(summaries).to_csv(comparison_csv_path, index=False)
    combined_slices.to_csv(disparities_csv_path, index=False)
    write_audit_markdown(summaries, combined_slices, diagnosis, report_md_path)
    write_auditor_dashboard_html(summaries, combined_slices, diagnosis, dashboard_html_path)

    print(f"\nSorties B5 écrites :")
    print(f"  Métriques CSV  : {comparison_csv_path}")
    print(f"  Disparités CSV : {disparities_csv_path}")
    print(f"  Rapport MD     : {report_md_path}")
    print(f"  Dashboard HTML : {dashboard_html_path}")

    return {
        "summaries": summaries,
        "diagnosis": diagnosis,
        "comparison_csv_path": comparison_csv_path,
        "disparities_csv_path": disparities_csv_path,
        "report_md_path": report_md_path,
        "dashboard_html_path": dashboard_html_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B5 Auditor agent on Option 1 prediction files.")
    parser.add_argument(
        "--parquets",
        nargs="+",
        type=Path,
        default=[
            PREDICTIONS_DIR / "normal__qwen2.5-3b__persona.parquet",
            PREDICTIONS_DIR / "normal__qwen2.5-7b__persona.parquet",
        ],
    )
    parser.add_argument("--auditor-model", default="qwen2.5-7b")
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        run_b5_audit(
            parquet_paths=args.parquets,
            auditor_model=args.auditor_model,
            backend=args.backend,
            use_llm=not args.no_llm,
        )
    )


if __name__ == "__main__":
    main()
