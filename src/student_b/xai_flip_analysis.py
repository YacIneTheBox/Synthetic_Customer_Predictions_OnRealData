"""B8 XAI counterfactual flip-rate analysis compared with Student A's uplift model features."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.shared.paths import TEST_PROFILES, TRACES_DIR, XAI_DIR
from src.student_b.customer_agent import (
    TREATMENTS,
    build_customer_messages,
    parse_customer_decision_with_probs,
)
from src.student_b.email_renderer import render_email
from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.population_agent import format_tabular_profile
from src.student_b.profile_sampler import assert_no_outcome_leakage, sample_customer_profiles

ATTRIBUTES: tuple[str, ...] = ("category", "history", "newbie", "channel", "zip_code", "recency")


def aggregate_uplift_top_features(csv_path: Path) -> dict[str, float]:
    """Aggregate Student A's one-hot feature importances into the 6 semantic attributes."""
    df = pd.read_csv(csv_path)
    totals = {attr: 0.0 for attr in ATTRIBUTES}
    for row in df.to_dict(orient="records"):
        feat = str(row["feature"])
        val = float(row["importance_pct"])
        if feat in ("mens", "womens"):
            totals["category"] += val
        elif feat == "history":
            totals["history"] += val
        elif feat == "newbie":
            totals["newbie"] += val
        elif feat.startswith("channel_"):
            totals["channel"] += val
        elif feat.startswith("zip_"):
            totals["zip_code"] += val
        elif feat == "recency":
            totals["recency"] += val
    return {k: round(v, 4) for k, v in totals.items()}


def perturb_profile(profile: Mapping[str, Any], attribute: str) -> dict[str, Any]:
    """Flip exactly one semantic customer attribute while keeping all others fixed."""
    assert_no_outcome_leakage(profile)
    if attribute not in ATTRIBUTES:
        raise ValueError(f"Unknown attribute {attribute!r}. Expected one of {ATTRIBUTES}.")
    out = dict(profile)
    if attribute == "category":
        mens, womens = int(out["mens"]), int(out["womens"])
        if mens == 1 and womens == 1:
            out["mens"], out["womens"] = 1, 0
        elif mens == 1:
            out["mens"], out["womens"] = 0, 1
        else:
            out["mens"], out["womens"] = 1, 0
    elif attribute == "history":
        out["history"] = 650.0 if float(out["history"]) < 200.0 else 45.0
    elif attribute == "newbie":
        out["newbie"] = 0 if int(out["newbie"]) == 1 else 1
    elif attribute == "channel":
        out["channel"] = "Web" if str(out["channel"]) == "Phone" else "Phone"
    elif attribute == "zip_code":
        out["zip_code"] = "Rural" if str(out["zip_code"]) in ("Urban", "Suburban") else "Urban"
    elif attribute == "recency":
        out["recency"] = 11 if int(out["recency"]) <= 6 else 1
    return out


def _load_ckpt(path: Path) -> dict[tuple[int, str, str], dict[str, Any]]:
    out: dict[tuple[int, str, str], dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("parse_ok"):
                out[(int(item["customer_id"]), str(item["variant"]), str(item["treatment"]))] = item
    return out


def _append_ckpt(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def _best_policy(up_m: float, up_w: float) -> str:
    if max(up_m, up_w) <= 0.0:
        return "no_email"
    return "mens_email" if up_m >= up_w else "womens_email"


def _analyze_model_xai(
    model_name: str,
    rows_by_key: Mapping[tuple[int, str, str], dict[str, Any]],
    customer_ids: list[int],
    uplift_imp: Mapping[str, float],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    attr_rows = []
    for attr in ATTRIBUTES:
        visit_flips = []
        buy_flips = []
        policy_flips = []
        abs_buy_deltas = []
        abs_uplift_deltas = []

        for cid in customer_ids:
            base = {arm: rows_by_key.get((cid, "baseline", arm)) for arm in TREATMENTS}
            pert = {arm: rows_by_key.get((cid, attr, arm)) for arm in TREATMENTS}
            if any(v is None or not v["parse_ok"] for v in base.values()):
                continue
            if any(v is None or not v["parse_ok"] for v in pert.values()):
                continue

            for arm in ("Mens E-Mail", "Womens E-Mail"):
                b_row, p_row = base[arm], pert[arm]
                assert b_row is not None and p_row is not None
                visit_flips.append(int(b_row["pred_visit"] != p_row["pred_visit"]))
                buy_flips.append(int(b_row["pred_conversion"] != p_row["pred_conversion"]))
                b_bp = b_row["buy_prob"] if b_row["buy_prob"] is not None else float(b_row["pred_conversion"])
                p_bp = p_row["buy_prob"] if p_row["buy_prob"] is not None else float(p_row["pred_conversion"])
                abs_buy_deltas.append(abs(float(p_bp) - float(b_bp)))

            b_no = base["No E-Mail"]["buy_prob"] if base["No E-Mail"]["buy_prob"] is not None else float(base["No E-Mail"]["pred_conversion"])
            p_no = pert["No E-Mail"]["buy_prob"] if pert["No E-Mail"]["buy_prob"] is not None else float(pert["No E-Mail"]["pred_conversion"])
            b_m = (base["Mens E-Mail"]["buy_prob"] if base["Mens E-Mail"]["buy_prob"] is not None else float(base["Mens E-Mail"]["pred_conversion"])) - b_no
            b_w = (base["Womens E-Mail"]["buy_prob"] if base["Womens E-Mail"]["buy_prob"] is not None else float(base["Womens E-Mail"]["pred_conversion"])) - b_no
            p_m = (pert["Mens E-Mail"]["buy_prob"] if pert["Mens E-Mail"]["buy_prob"] is not None else float(pert["Mens E-Mail"]["pred_conversion"])) - p_no
            p_w = (pert["Womens E-Mail"]["buy_prob"] if pert["Womens E-Mail"]["buy_prob"] is not None else float(pert["Womens E-Mail"]["pred_conversion"])) - p_no

            policy_flips.append(int(_best_policy(b_m, b_w) != _best_policy(p_m, p_w)))
            abs_uplift_deltas.append(abs(max(p_m, p_w) - max(b_m, b_w)))

        attr_rows.append(
            {
                "model_name": model_name,
                "attribute": attr,
                "n_customers": len(policy_flips),
                "visit_flip_rate": float(np.mean(visit_flips)) if visit_flips else 0.0,
                "buy_flip_rate": float(np.mean(buy_flips)) if buy_flips else 0.0,
                "policy_flip_rate": float(np.mean(policy_flips)) if policy_flips else 0.0,
                "mean_abs_delta_buy_prob": float(np.mean(abs_buy_deltas)) if abs_buy_deltas else 0.0,
                "mean_abs_delta_uplift": float(np.mean(abs_uplift_deltas)) if abs_uplift_deltas else 0.0,
                "uplift_model_importance_pct": float(uplift_imp[attr]),
            }
        )

    df = pd.DataFrame(attr_rows)
    total_delta = float(df["mean_abs_delta_uplift"].sum())
    if total_delta > 0:
        df["xai_importance_pct"] = 100.0 * df["mean_abs_delta_uplift"] / total_delta
    else:
        df["xai_importance_pct"] = 100.0 / len(df)

    df["xai_rank"] = df["xai_importance_pct"].rank(ascending=False, method="min").astype(int)
    df["uplift_model_rank"] = df["uplift_model_importance_pct"].rank(ascending=False, method="min").astype(int)
    df = df.sort_values("xai_importance_pct", ascending=False).reset_index(drop=True)

    rho = float(spearmanr(df["xai_importance_pct"], df["uplift_model_importance_pct"]).statistic)
    top1_xai = str(df.loc[df["xai_rank"] == 1, "attribute"].iloc[0])
    top1_uplift = str(df.loc[df["uplift_model_rank"] == 1, "attribute"].iloc[0])
    top3_xai = set(df.nsmallest(3, "xai_rank")["attribute"])
    top3_uplift = set(df.nsmallest(3, "uplift_model_rank")["attribute"])
    summary = {
        "model_name": model_name,
        "n_customers": int(df["n_customers"].min()) if len(df) else 0,
        "spearman_r": rho,
        "top1_xai": top1_xai,
        "top1_uplift_model": top1_uplift,
        "top1_match": top1_xai == top1_uplift,
        "top3_overlap": len(top3_xai & top3_uplift),
    }
    return df, summary


def _write_b8_markdown(flip_df: pd.DataFrame, summary_df: pd.DataFrame, output_path: Path) -> Path:
    lines = [
        "# Rapport B8 : Explicabilité contrefactuelle (XAI) vs modèle d'uplift causal",
        "",
        "## Synthèse d'alignement avec le T-Learner de Student A",
        "",
        "| Modèle | Clients | Spearman (rang) | Top-1 LLM | Top-1 T-Learner | Recouvrement Top-3 |",
        "| :--- | ---: | ---: | :--- | :--- | :---: |",
    ]
    for r in summary_df.to_dict(orient="records"):
        lines.append(
            f"| `{r['model_name']}` | {r['n_customers']} | {r['spearman_r']:.3f} | "
            f"`{r['top1_xai']}` | `{r['top1_uplift_model']}` | {r['top3_overlap']}/3 |"
        )
    lines.extend(
        [
            "",
            "## Taux de bascule (flip rates) et parts d'importance par attribut",
            "",
            "| Modèle | Attribut | Flip visite | Flip achat | Flip politique | `|Δ buy_prob|` | `|Δ uplift|` | Part LLM (%) | Part T-Learner (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in flip_df.to_dict(orient="records"):
        lines.append(
            f"| `{r['model_name']}` | `{r['attribute']}` | {r['visit_flip_rate']:.1%} | {r['buy_flip_rate']:.1%} | "
            f"{r['policy_flip_rate']:.1%} | {r['mean_abs_delta_buy_prob']:.4f} | {r['mean_abs_delta_uplift']:.4f} | "
            f"{r['xai_importance_pct']:.1f}% | {r['uplift_model_importance_pct']:.1f}% |"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


_XAI_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dashboard XAI B8 — Flip Rates vs T-Learner</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#18202c; --muted:#5d6a7e; --border:#dfe4ec; --llm:#2563eb; --uplift:#15803d; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#0f141c; --card:#161d28; --ink:#e5ebf3; --muted:#93a1b5; --border:#263142; --llm:#60a5fa; --uplift:#4ade80; }
  }
  * { box-sizing: border-box; }
  body { margin:0; padding:20px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--ink); font-size:14px; }
  h1 { margin:0 0 6px; font-size:20px; } h2 { margin:0 0 10px; font-size:15px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:14px; overflow-x:auto; }
  .row { margin-bottom:10px; }
  .lbl { display:flex; justify-content:space-between; font-size:12px; margin-bottom:3px; font-variant-numeric:tabular-nums; }
  .bar-wrap { display:flex; flex-direction:column; gap:3px; }
  .track { background:var(--bg); border:1px solid var(--border); border-radius:5px; height:11px; overflow:hidden; }
  .fill-llm { background:var(--llm); height:100%; } .fill-up { background:var(--uplift); height:100%; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); font-variant-numeric:tabular-nums; }
  th { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
  <h1>Dashboard XAI B8 — Contrefactuels LLM vs T-Learner Causal</h1>
  <div id="content"></div>
<script id="xai-data" type="application/json">__XAI_DATA__</script>
<script>
const D = JSON.parse(document.getElementById("xai-data").textContent);
const esc = v => String(v ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const pct = v => (Number(v) * 100).toFixed(1) + "%";
const root = document.getElementById("content");
root.innerHTML = D.summaries.map(s => {
  const rows = D.flips.filter(r => r.model_name === s.model_name);
  return `<div class="card">
    <h2>${esc(s.model_name)} · Spearman = ${s.spearman_r.toFixed(3)} · Top-3 = ${s.top3_overlap}/3 (Bleu: LLM, Vert: T-Learner)</h2>
    ${rows.map(r => `<div class="row">
      <div class="lbl"><strong>${esc(r.attribute)}</strong><span>LLM ${r.xai_importance_pct.toFixed(1)}% · T-Learner ${r.uplift_model_importance_pct.toFixed(1)}% · Flip politique ${pct(r.policy_flip_rate)}</span></div>
      <div class="bar-wrap">
        <div class="track"><div class="fill-llm" style="width:${Math.min(100, r.xai_importance_pct).toFixed(1)}%"></div></div>
        <div class="track"><div class="fill-up" style="width:${Math.min(100, r.uplift_model_importance_pct).toFixed(1)}%"></div></div>
      </div>
    </div>`).join("")}
  </div>`;
}).join("") + `<div class="card"><h2>Tableau complet</h2><table>
  <thead><tr><th>Modèle</th><th>Attribut</th><th>Flip visite</th><th>Flip achat</th><th>Flip politique</th><th>|Δ uplift|</th><th>Part LLM</th><th>Part T-Learner</th></tr></thead>
  <tbody>${D.flips.map(r => `<tr><td>${esc(r.model_name)}</td><td><strong>${esc(r.attribute)}</strong></td><td>${pct(r.visit_flip_rate)}</td><td>${pct(r.buy_flip_rate)}</td><td>${pct(r.policy_flip_rate)}</td><td>${r.mean_abs_delta_uplift.toFixed(4)}</td><td>${r.xai_importance_pct.toFixed(1)}%</td><td>${r.uplift_model_importance_pct.toFixed(1)}%</td></tr>`).join("")}</tbody>
</table></div>`;
</script>
</body>
</html>
"""


def _write_b8_dashboard(flip_df: pd.DataFrame, summary_df: pd.DataFrame, output_path: Path) -> Path:
    payload = {"flips": flip_df.to_dict(orient="records"), "summaries": summary_df.to_dict(orient="records")}
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_XAI_HTML.replace("__XAI_DATA__", safe_json), encoding="utf-8")
    return output_path


async def run_b8_xai(
    models: Sequence[str] = ("qwen2.5-3b", "qwen2.5-7b"),
    backend: str = "local_ollama",
    n_customers: int = 30,
    seed: int = 42,
    profiles_path: Path = TEST_PROFILES,
    uplift_features_path: Path = XAI_DIR / "uplift_model_top_features.csv",
    xai_dir: Path = XAI_DIR,
    traces_dir: Path = TRACES_DIR,
    chunk_size: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    profiles_df = sample_customer_profiles(n=5000, seed=seed, profiles_path=profiles_path).head(n_customers).reset_index(drop=True)
    uplift_imp = aggregate_uplift_top_features(uplift_features_path)
    emails_by_arm = {arm: render_email(arm, version="v1") for arm in TREATMENTS}
    eff_chunk = chunk_size or (240 if backend == "colab_vllm" else 60)
    ckpt_dir = traces_dir / "checkpoints"
    variants = ("baseline",) + ATTRIBUTES

    all_flip_dfs = []
    summaries = []

    for model_key in models:
        client = AsyncInferenceClient(model_key=model_key, backend=backend, transport=transport)
        ckpt_path = ckpt_dir / f"b8_xai__{client.model_name}__n{len(profiles_df)}_s{seed}.jsonl"
        existing = _load_ckpt(ckpt_path)
        pending: list[InferenceRequest] = []
        customer_ids = [int(r["customer_id"]) for r in profiles_df.to_dict(orient="records")]

        for rec in profiles_df.to_dict(orient="records"):
            cid = int(rec["customer_id"])
            for variant in variants:
                profile_v = rec if variant == "baseline" else perturb_profile(rec, variant)
                text_v = format_tabular_profile(profile_v)
                for arm in TREATMENTS:
                    if (cid, variant, arm) in existing:
                        continue
                    pending.append(
                        InferenceRequest(
                            messages=build_customer_messages(
                                persona_text=text_v,
                                rendered_email=emails_by_arm[arm],
                                include_reason=True,
                                include_probs=True,
                            ),
                            metadata={"customer_id": cid, "variant": variant, "treatment": arm},
                            temperature=0.0,
                            max_tokens=110,
                            json_mode=True,
                        )
                    )

        rows_by_key = dict(existing)
        total = len(profiles_df) * len(variants) * len(TREATMENTS)
        print(f"\n=== [B8 {client.model_name}] {len(profiles_df)} clients × 7 variantes × 3 bras = {total} appels (cache={len(existing)}) ===")
        for start in range(0, len(pending), eff_chunk):
            chunk = pending[start : start + eff_chunk]
            responses = await client.run_batch(chunk)
            batch_ok = []
            for resp in responses:
                cid = int(resp.metadata["customer_id"])
                variant = str(resp.metadata["variant"])
                arm = str(resp.metadata["treatment"])
                pv, pc, v_prob, b_prob, _reason, dec_ok = parse_customer_decision_with_probs(
                    resp.parsed_json if resp.parse_ok else None
                )
                parse_ok = bool(resp.parse_ok and dec_ok)
                row = {
                    "customer_id": cid,
                    "variant": variant,
                    "treatment": arm,
                    "pred_visit": pv,
                    "pred_conversion": pc,
                    "visit_prob": v_prob,
                    "buy_prob": b_prob,
                    "parse_ok": parse_ok,
                }
                rows_by_key[(cid, variant, arm)] = row
                if parse_ok:
                    batch_ok.append(row)
            _append_ckpt(ckpt_path, batch_ok)
            print(f"  [{client.model_name} | XAI] {len(rows_by_key)}/{total}", flush=True)

        flip_df_m, summary_m = _analyze_model_xai(client.model_name, rows_by_key, customer_ids, uplift_imp)
        all_flip_dfs.append(flip_df_m)
        summaries.append(summary_m)
        print(
            f"  -> {client.model_name}: Spearman={summary_m['spearman_r']:.3f}, "
            f"top1={summary_m['top1_xai']} (T-Learner: {summary_m['top1_uplift_model']}), "
            f"top3_overlap={summary_m['top3_overlap']}/3"
        )

    flip_df = pd.concat(all_flip_dfs, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    xai_dir.mkdir(parents=True, exist_ok=True)
    flip_csv = xai_dir / "b8_xai_flip_rates.csv"
    sum_csv = xai_dir / "b8_xai_comparison_summary.csv"
    report_md = xai_dir / "b8_xai_report.md"
    dash_html = traces_dir / "b8_xai_dashboard.html"

    flip_df.to_csv(flip_csv, index=False)
    summary_df.to_csv(sum_csv, index=False)
    _write_b8_markdown(flip_df, summary_df, report_md)
    _write_b8_dashboard(flip_df, summary_df, dash_html)
    print(f"\nB8 terminé en {time.perf_counter() - t0:.1f}s -> {flip_csv} | {report_md} | {dash_html}")
    return {
        "flip_rates_df": flip_df,
        "summary_df": summary_df,
        "flip_rates_csv_path": flip_csv,
        "summary_csv_path": sum_csv,
        "report_md_path": report_md,
        "dashboard_html_path": dash_html,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B8 XAI counterfactual flip-rate analysis.")
    parser.add_argument("--models", nargs="+", default=["qwen2.5-3b", "qwen2.5-7b"])
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--n-customers", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(
        run_b8_xai(
            models=args.models,
            backend=args.backend,
            n_customers=args.n_customers,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
