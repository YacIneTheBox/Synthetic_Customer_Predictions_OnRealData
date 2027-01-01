"""B3 end-to-end pipeline: sample -> personas -> e-mails -> customer reactions -> HTML inspector."""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.shared.paths import PREDICTIONS_DIR, TEST_PROFILES, TRACES_DIR
from src.shared.schema_bridge import save_predictions_bundle
from src.student_b.customer_agent import TREATMENTS, CustomerAgent
from src.student_b.email_renderer import render_email
from src.student_b.inference_client import AsyncInferenceClient
from src.student_b.population_agent import PersonaRecord, PopulationAgent
from src.student_b.profile_sampler import purchase_group, sample_customer_profiles
from src.student_b.trace_viewer import generate_inspector_html


def _print_sample_trace(
    rec: dict[str, Any],
    persona: PersonaRecord,
    preds_df: pd.DataFrame,
    reasons: dict[tuple[int, str, int], str],
    prompt_version: str,
) -> None:
    cid = int(rec["customer_id"])
    print(f"\n--- Trace détaillée : customer_id={cid} ({purchase_group(rec)}) ---")
    print(
        f"  [1. Profil CSV]  recency={rec['recency']}m | history=${float(rec['history']):.2f} | "
        f"mens={rec['mens']}, womens={rec['womens']} | {rec['zip_code']} | "
        f"newbie={rec['newbie']} | {rec['channel']}"
    )
    print(f"  [2. Persona]     {persona.persona_text}")
    print(f"  [3. E-mails v{prompt_version[1:]}]  {' | '.join(TREATMENTS)}")
    c_rows = preds_df[preds_df["customer_id"] == cid]
    for arm in TREATMENTS:
        sub = c_rows[c_rows["treatment"] == arm].sort_values("sample_id")
        parts = []
        for r in sub.to_dict(orient="records"):
            pv = "null" if pd.isna(r["pred_visit"]) else int(r["pred_visit"])
            pc = "null" if pd.isna(r["pred_conversion"]) else int(r["pred_conversion"])
            reason = reasons.get((cid, arm, int(r["sample_id"])))
            r_txt = f' ("{reason}")' if reason else ""
            parts.append(f"s{int(r['sample_id'])}:v={pv},b={pc}{r_txt}")
        ok_sub = sub[sub["parse_ok"].astype(bool)]
        mv = ok_sub["pred_visit"].mean() if len(ok_sub) else float("nan")
        mb = ok_sub["pred_conversion"].mean() if len(ok_sub) else float("nan")
        print(f"  [4-5. {arm:13s}]  {' | '.join(parts)}  => p_visit={mv:.2f}, p_buy={mb:.2f}")


async def run_b3_pipeline(
    model_key: str = "qwen2.5-3b",
    backend: str = "local_ollama",
    n_customers: int = 100,
    n_samples: int = 2,
    seed: int = 42,
    experiment: str = "sample_100",
    prompt_version: str = "v1",
    prompt_mode: str = "persona",
    reason_mode: str = "first_sample",
    show_samples: int = 2,
    profiles_path: Path = TEST_PROFILES,
    predictions_dir: Path = PREDICTIONS_DIR,
    traces_dir: Path = TRACES_DIR,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    run_slug = f"{experiment}__{model_key}__{prompt_mode}"
    persona_cache_path = traces_dir / f"personas__{model_key}__{prompt_version}__{prompt_mode}.jsonl"
    inspector_html_path = traces_dir / f"{run_slug}_inspector.html"

    print(f"[ÉTAPE 1/5] Échantillonnage de {n_customers} profils sans outcome (seed={seed})...")
    profiles_df = sample_customer_profiles(n=n_customers, seed=seed, profiles_path=profiles_path)
    counts = profiles_df.apply(purchase_group, axis=1).value_counts().to_dict()
    print(f"  -> {len(profiles_df)} profils chargés | répartition : {counts}")

    client = AsyncInferenceClient(model_key=model_key, backend=backend, transport=transport)

    print(
        f"\n[ÉTAPE 2/5] Population Agent ({client.provider_model_id}, mode={prompt_mode})..."
    )

    def pop_progress(done: int, total: int, cached: int) -> None:
        print(f"  -> Personas : {done}/{total} prêts (cache={cached})", flush=True)

    personas = await PopulationAgent().generate_personas(
        profiles_df=profiles_df,
        client=client,
        prompt_version=prompt_version,
        prompt_mode=prompt_mode,
        cache_path=persona_cache_path,
        chunk_size=25,
        on_progress=pop_progress,
    )
    pop_ok = sum(p.parse_ok for p in personas.values()) / len(personas)
    print(f"  -> Personas OK : {pop_ok:.1%} | cache : {persona_cache_path}")

    print(f"\n[ÉTAPE 3/5] Rendu déterministe des e-mails (version={prompt_version})...")
    for arm in TREATMENTS:
        em = render_email(arm, version=prompt_version)
        subj = em.subject if em.subject else "(aucun e-mail)"
        print(f"  -> {arm:13s} : {subj}")

    total_calls = len(profiles_df) * len(TREATMENTS) * n_samples
    print(
        f"\n[ÉTAPE 4/5] Customer Agent : {total_calls} tirages "
        f"({len(profiles_df)} clients × {len(TREATMENTS)} bras × {n_samples} samples, reason={reason_mode})..."
    )

    def cust_progress(done: int, total: int, rows_so_far: list[dict[str, Any]]) -> None:
        ok_rows = [r for r in rows_so_far if r["parse_ok"]]
        ok_pct = len(ok_rows) / max(len(rows_so_far), 1)
        arm_txt = []
        for arm in TREATMENTS:
            sub = [r for r in ok_rows if r["treatment"] == arm]
            if sub:
                v = sum(r["pred_visit"] for r in sub) / len(sub)
                b = sum(r["pred_conversion"] for r in sub) / len(sub)
                arm_txt.append(f"{arm.split()[0]}:v={v:.0%}/b={b:.0%}")
        print(f"  -> {done:4d}/{total} | parse_ok={ok_pct:.1%} | {' | '.join(arm_txt)}", flush=True)

    preds_df, reasons = await CustomerAgent().simulate_responses(
        profiles_df=profiles_df,
        personas=personas,
        client=client,
        experiment=experiment,
        prompt_version=prompt_version,
        prompt_mode=prompt_mode,
        n_samples=n_samples,
        reason_mode=reason_mode,
        treatments=TREATMENTS,
        chunk_size=60,
        on_progress=cust_progress,
    )

    print("\n[ÉTAPE 5/5] Sauvegarde (Parquet Option 1 + CSV Student A + Inspecteur HTML)...")
    method_name = f"{experiment}_{model_key}"
    parquet_path, csv_path = save_predictions_bundle(
        preds_df,
        method_name=method_name,
        predictions_dir=predictions_dir,
        parquet_filename=f"{run_slug}.parquet",
    )
    generate_inspector_html(
        profiles_df=profiles_df,
        personas=personas,
        predictions_df=preds_df,
        reasons=reasons,
        output_path=inspector_html_path,
        prompt_version=prompt_version,
    )

    wall_s = time.perf_counter() - t0
    ok_df = preds_df[preds_df["parse_ok"].astype(bool)].copy()
    inconsistencies = int(((ok_df["pred_conversion"] == 1) & (ok_df["pred_visit"] == 0)).sum())
    parse_ok_rate = float(preds_df["parse_ok"].astype(bool).mean())

    grp_map = {int(r["customer_id"]): purchase_group(r) for r in profiles_df.to_dict(orient="records")}
    ok_df["_group"] = ok_df["customer_id"].map(grp_map)

    print(f"\n=== Résumé B3 ({wall_s:.1f}s | parse_ok={parse_ok_rate:.1%} | buy>visit={inconsistencies}) ===")
    for arm in TREATMENTS:
        sub = ok_df[ok_df["treatment"] == arm]
        print(f"  {arm:13s} : visit={sub['pred_visit'].mean():.1%}, buy={sub['pred_conversion'].mean():.1%}")
    print("\nPar groupe d'achat passé :")
    for grp in ["Men's only", "Women's only", "Both"]:
        sub_g = ok_df[ok_df["_group"] == grp]
        if len(sub_g) == 0:
            continue
        cells = []
        for arm in TREATMENTS:
            sub_a = sub_g[sub_g["treatment"] == arm]
            cells.append(f"{arm.split()[0]} v={sub_a['pred_visit'].mean():.1%}/b={sub_a['pred_conversion'].mean():.1%}")
        print(f"  {grp:13s} : {' | '.join(cells)}")

    for rec in profiles_df.head(show_samples).to_dict(orient="records"):
        _print_sample_trace(rec, personas[int(rec["customer_id"])], preds_df, reasons, prompt_version)

    print(f"\nFichiers générés :")
    print(f"  Parquet Option 1 : {parquet_path}")
    print(f"  CSV Student A    : {csv_path}")
    print(f"  Cache personas   : {persona_cache_path}")
    print(f"  Inspecteur HTML  : {inspector_html_path}")

    return {
        "parquet_path": parquet_path,
        "csv_path": csv_path,
        "persona_cache_path": persona_cache_path,
        "inspector_html_path": inspector_html_path,
        "parse_ok_rate": parse_ok_rate,
        "inconsistencies": inconsistencies,
        "wall_s": wall_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B3 synthetic customer simulation pipeline.")
    parser.add_argument("--model", default="qwen2.5-3b")
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--n-customers", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment", default="sample_100")
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--prompt-mode", default="persona", choices=["persona", "tabular"])
    parser.add_argument("--reason-mode", default="first_sample", choices=["first_sample", "all", "none"])
    parser.add_argument("--show-samples", type=int, default=2)
    args = parser.parse_args()

    asyncio.run(
        run_b3_pipeline(
            model_key=args.model,
            backend=args.backend,
            n_customers=args.n_customers,
            n_samples=args.n_samples,
            seed=args.seed,
            experiment=args.experiment,
            prompt_version=args.prompt_version,
            prompt_mode=args.prompt_mode,
            reason_mode=args.reason_mode,
            show_samples=args.show_samples,
        )
    )


if __name__ == "__main__":
    main()
