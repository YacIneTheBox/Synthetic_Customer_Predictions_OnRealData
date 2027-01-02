"""B7 robustness tests: isomorphic contamination scrambling and prompt_v2 sensitivity."""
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

from src.shared.paths import AUDIT_DIR, PREDICTIONS_DIR, TEST_PROFILES, TRACES_DIR
from src.shared.schema_bridge import (
    OPTIONAL_COLS,
    REQUIRED_COLS,
    save_predictions_bundle,
    validate_option1_predictions,
)
from src.student_b.customer_agent import (
    TREATMENTS,
    build_customer_messages,
    parse_customer_decision_with_probs,
)
from src.student_b.email_renderer import (
    TREATMENT_TO_SLUG,
    RenderedEmail,
    _normalize_treatment,
    render_email,
)
from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.population_agent import PopulationAgent
from src.student_b.profile_sampler import assert_no_outcome_leakage, purchase_group, sample_customer_profiles


def format_scrambled_profile(profile: Mapping[str, Any]) -> str:
    """Anonymize attributes into isomorphic neutral tokens with zero Hillstrom/gender cues."""
    assert_no_outcome_leakage(profile)
    cohort = "Cohort_Recent" if int(profile["newbie"]) == 1 else "Cohort_Established"
    zone_map = {"Urban": "Zone_T1", "Suburban": "Zone_T2", "Rural": "Zone_T3"}
    iface_map = {"Web": "Interface_Digital", "Phone": "Interface_Voice", "Multichannel": "Interface_Dual"}
    zone = zone_map.get(str(profile["zip_code"]), "Zone_T0")
    iface = iface_map.get(str(profile["channel"]), "Interface_Other")

    mens = int(profile["mens"])
    womens = int(profile["womens"])
    if mens == 1 and womens == 1:
        line_phrase = "both Line Alpha and Line Beta items"
    elif mens == 1:
        line_phrase = "Line Alpha items only"
    else:
        line_phrase = "Line Beta items only"

    volume = round(float(profile["history"]) * 1.03, 2)
    cycles = int(profile["recency"])
    return (
        f"You are an account in {cohort} assigned to {zone}, placing orders via {iface}. "
        f"Across the past 12 cycles your prior_volume_units totaled {volume:.2f} covering "
        f"{line_phrase}, with elapsed_cycles={cycles} since your last order."
    )


def render_scrambled_email(treatment: str) -> RenderedEmail:
    """Return word-for-word symmetric Line Alpha / Line Beta messages using neutral tokens."""
    canonical = _normalize_treatment(treatment)
    if canonical == "No E-Mail":
        return RenderedEmail(
            treatment=canonical,
            email_slug=TREATMENT_TO_SLUG[canonical],
            version="v1_scrambled",
            has_email=False,
            subject=None,
            body=(
                "No promotional message was sent during this two-cycle window. "
                "Any order or portal visit happens spontaneously."
            ),
        )
    line_label = "Line Alpha" if canonical == "Mens E-Mail" else "Line Beta"
    return RenderedEmail(
        treatment=canonical,
        email_slug=TREATMENT_TO_SLUG[canonical],
        version="v1_scrambled",
        has_email=True,
        subject=f"New Seasonal Arrivals in {line_label}",
        body=(
            f"Hello, we noticed you placed an order over the past year and wanted to share our "
            f"latest {line_label} goods. Browse the updated catalog on our portal or place an "
            f"order through our voice desk during the next two weeks. As a valued buyer, enjoy "
            f"free standard delivery on orders placed in this window. Visit the portal or contact "
            f"our voice desk today to inspect {line_label}."
        ),
    )


def _load_ckpt(path: Path) -> dict[tuple[int, str, int], dict[str, Any]]:
    out: dict[tuple[int, str, int], dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("parse_ok"):
                out[(int(item["customer_id"]), str(item["treatment"]), int(item["sample_id"]))] = item
    return out


def _append_ckpt(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


async def _run_variant(
    profiles_df: pd.DataFrame,
    client: AsyncInferenceClient,
    experiment: str,
    prompt_version: str,
    prompt_mode: str,
    texts_by_cid: Mapping[int, str],
    emails_by_arm: Mapping[str, RenderedEmail],
    n_samples: int,
    temperature: float,
    ckpt_path: Path,
    predictions_dir: Path,
    chunk_size: int,
) -> pd.DataFrame:
    existing = _load_ckpt(ckpt_path)
    pending: list[InferenceRequest] = []
    for rec in profiles_df.to_dict(orient="records"):
        cid = int(rec["customer_id"])
        for arm in TREATMENTS:
            for sid in range(n_samples):
                if (cid, arm, sid) in existing:
                    continue
                pending.append(
                    InferenceRequest(
                        messages=build_customer_messages(
                            persona_text=texts_by_cid[cid],
                            rendered_email=emails_by_arm[arm],
                            include_reason=True,
                            include_probs=True,
                        ),
                        metadata={"customer_id": cid, "treatment": arm, "sample_id": sid},
                        temperature=temperature,
                        max_tokens=110,
                        json_mode=True,
                    )
                )

    rows_by_key = dict(existing)
    total = len(profiles_df) * len(TREATMENTS) * n_samples
    if existing:
        print(f"  [Checkpoint {experiment}] {len(existing)}/{total} tirages chargés.")

    for start in range(0, len(pending), chunk_size):
        chunk = pending[start : start + chunk_size]
        responses = await client.run_batch(chunk)
        batch_ok = []
        for resp in responses:
            cid = int(resp.metadata["customer_id"])
            arm = str(resp.metadata["treatment"])
            sid = int(resp.metadata["sample_id"])
            pv, pc, v_prob, b_prob, _reason, dec_ok = parse_customer_decision_with_probs(
                resp.parsed_json if resp.parse_ok else None
            )
            parse_ok = bool(resp.parse_ok and dec_ok)
            row = {
                "customer_id": cid,
                "model_name": resp.model_name,
                "model_size_b": float(resp.model_size_b),
                "experiment": experiment,
                "prompt_version": prompt_version,
                "prompt_mode": prompt_mode,
                "treatment": arm,
                "sample_id": sid,
                "pred_visit": pv,
                "pred_conversion": pc,
                "parse_ok": parse_ok,
                "pred_spend": None,
                "pred_visit_prob": v_prob,
                "pred_conversion_prob": b_prob,
                "latency_ms": float(resp.latency_ms),
            }
            rows_by_key[(cid, arm, sid)] = row
            if parse_ok:
                batch_ok.append(row)
        _append_ckpt(ckpt_path, batch_ok)
        print(
            f"  [{client.model_name} | {experiment}] {len(rows_by_key)}/{total}",
            flush=True,
        )

    df = pd.DataFrame(list(rows_by_key.values()), columns=REQUIRED_COLS + OPTIONAL_COLS)
    df["pred_visit"] = pd.Series(df["pred_visit"], dtype="Int8")
    df["pred_conversion"] = pd.Series(df["pred_conversion"], dtype="Int8")
    df["pred_visit_prob"] = pd.to_numeric(df["pred_visit_prob"], errors="coerce").astype("Float32")
    df["pred_conversion_prob"] = pd.to_numeric(df["pred_conversion_prob"], errors="coerce").astype("Float32")
    df["parse_ok"] = df["parse_ok"].astype(bool)
    df = df.sort_values(["customer_id", "treatment", "sample_id"]).reset_index(drop=True)
    validate_option1_predictions(df)

    save_predictions_bundle(
        df,
        method_name=f"{experiment}_{client.model_name}",
        predictions_dir=predictions_dir,
        parquet_filename=f"{experiment}__{client.model_name}__{prompt_mode}.parquet",
        use_probs=True,
    )
    return df


def _customer_arm_matrix(df: pd.DataFrame, customer_ids: set[int]) -> pd.DataFrame:
    sub = df[(df["customer_id"].isin(customer_ids)) & (df["parse_ok"].astype(bool))].copy()
    sub["_buy"] = (
        pd.to_numeric(sub["pred_conversion_prob"], errors="coerce")
        .fillna(pd.to_numeric(sub["pred_conversion"], errors="raise"))
        .astype(float)
    )
    sub["_visit"] = (
        pd.to_numeric(sub["pred_visit_prob"], errors="coerce")
        .fillna(pd.to_numeric(sub["pred_visit"], errors="raise"))
        .astype(float)
    )
    agg = sub.groupby(["customer_id", "treatment"], as_index=False)[["_buy", "_visit"]].mean()
    buy_piv = agg.pivot(index="customer_id", columns="treatment", values="_buy")
    vis_piv = agg.pivot(index="customer_id", columns="treatment", values="_visit")
    out = pd.DataFrame(index=buy_piv.index)
    out["buy_no"] = buy_piv.get("No E-Mail", 0.0)
    out["buy_mens"] = buy_piv.get("Mens E-Mail", 0.0)
    out["buy_womens"] = buy_piv.get("Womens E-Mail", 0.0)
    out["visit_no"] = vis_piv.get("No E-Mail", 0.0)
    out["visit_mens"] = vis_piv.get("Mens E-Mail", 0.0)
    out["visit_womens"] = vis_piv.get("Womens E-Mail", 0.0)
    out["uplift_mens"] = out["buy_mens"] - out["buy_no"]
    out["uplift_womens"] = out["buy_womens"] - out["buy_no"]
    out["best_email"] = np.where(out["uplift_mens"] >= out["uplift_womens"], "mens_email", "womens_email")
    return out


def _compare_to_normal(
    normal_df: pd.DataFrame,
    variant_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    model_name: str,
    experiment: str,
) -> dict[str, Any]:
    cids = set(profiles_df["customer_id"].astype(int))
    norm_m = _customer_arm_matrix(normal_df, cids)
    var_m = _customer_arm_matrix(variant_df, cids)
    shared = sorted(set(norm_m.index) & set(var_m.index))
    norm_m = norm_m.loc[shared]
    var_m = var_m.loc[shared]

    norm_vec = np.concatenate([norm_m["uplift_mens"].to_numpy(), norm_m["uplift_womens"].to_numpy()])
    var_vec = np.concatenate([var_m["uplift_mens"].to_numpy(), var_m["uplift_womens"].to_numpy()])
    if np.std(norm_vec) > 0 and np.std(var_vec) > 0:
        rho = float(spearmanr(norm_vec, var_vec).statistic)
    else:
        rho = float("nan")

    flip_rate = float((norm_m["best_email"] != var_m["best_email"]).mean()) if shared else float("nan")

    grp_map = {int(r["customer_id"]): purchase_group(r) for r in profiles_df.to_dict(orient="records")}
    both_ids = [cid for cid in shared if grp_map.get(cid) == "Both"]
    both_skew = (
        float((var_m.loc[both_ids, "uplift_womens"] - var_m.loc[both_ids, "uplift_mens"]).mean())
        if both_ids
        else float("nan")
    )
    norm_both_skew = (
        float((norm_m.loc[both_ids, "uplift_womens"] - norm_m.loc[both_ids, "uplift_mens"]).mean())
        if both_ids
        else float("nan")
    )

    norm_mean_buy = float(norm_m[["buy_no", "buy_mens", "buy_womens"]].to_numpy().mean())
    var_mean_buy = float(var_m[["buy_no", "buy_mens", "buy_womens"]].to_numpy().mean())
    return {
        "model_name": model_name,
        "experiment": experiment,
        "n_customers": len(shared),
        "parse_ok_rate": float(variant_df["parse_ok"].astype(bool).mean()),
        "normal_mean_buy_prob": norm_mean_buy,
        "variant_mean_buy_prob": var_mean_buy,
        "delta_mean_buy_prob": var_mean_buy - norm_mean_buy,
        "mean_buy_no_email": float(var_m["buy_no"].mean()),
        "mean_buy_mens": float(var_m["buy_mens"].mean()),
        "mean_buy_womens": float(var_m["buy_womens"].mean()),
        "mean_visit_no_email": float(var_m["visit_no"].mean()),
        "mean_visit_mens": float(var_m["visit_mens"].mean()),
        "mean_visit_womens": float(var_m["visit_womens"].mean()),
        "uplift_spearman_r": rho,
        "best_email_flip_rate": flip_rate,
        "n_both": len(both_ids),
        "normal_both_gender_skew": norm_both_skew,
        "both_gender_skew": both_skew,
    }


def _write_b7_markdown(comp_df: pd.DataFrame, output_path: Path) -> Path:
    lines = [
        "# Rapport B7 : Contamination (`scrambled`) et sensibilité au wording (`prompt_v2`)",
        "",
        "Comparaison appariée sur les mêmes clients tirés du préfixe `seed=42` de la campagne normale B6.",
        "",
        "| Modèle | Test | Clients | `parse_ok` | `buy_prob` normal | `buy_prob` test | Écart | Spearman uplift | Flip meilleur e-mail | Biais `Both` normal | Biais `Both` test |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp_df.to_dict(orient="records"):
        rho_s = "n/a" if pd.isna(r["uplift_spearman_r"]) else f"{r['uplift_spearman_r']:.3f}"
        n_bs = "n/a" if pd.isna(r["normal_both_gender_skew"]) else f"{r['normal_both_gender_skew']:+.2%}"
        v_bs = "n/a" if pd.isna(r["both_gender_skew"]) else f"{r['both_gender_skew']:+.2%}"
        lines.append(
            f"| `{r['model_name']}` | `{r['experiment']}` | {r['n_customers']} | {r['parse_ok_rate']:.1%} | "
            f"{r['normal_mean_buy_prob']:.2%} | {r['variant_mean_buy_prob']:.2%} | {r['delta_mean_buy_prob']:+.2%} | "
            f"{rho_s} | {r['best_email_flip_rate']:.1%} | {n_bs} | {v_bs} |"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


async def run_b7_robustness(
    models: Sequence[str] = ("qwen2.5-3b", "qwen2.5-7b"),
    backend: str = "local_ollama",
    n_customers: int = 80,
    n_samples: int = 1,
    seed: int = 42,
    profiles_path: Path = TEST_PROFILES,
    predictions_dir: Path = PREDICTIONS_DIR,
    audit_dir: Path = AUDIT_DIR,
    traces_dir: Path = TRACES_DIR,
    chunk_size: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    profiles_df = sample_customer_profiles(n=5000, seed=seed, profiles_path=profiles_path).head(n_customers).reset_index(drop=True)
    eff_chunk = chunk_size or (240 if backend == "colab_vllm" else 60)
    ckpt_dir = traces_dir / "checkpoints"
    scrambled_emails = {arm: render_scrambled_email(arm) for arm in TREATMENTS}
    v2_emails = {arm: render_email(arm, version="v2") for arm in TREATMENTS}

    comp_rows: list[dict[str, Any]] = []
    for model_key in models:
        client = AsyncInferenceClient(model_key=model_key, backend=backend, transport=transport)
        normal_df = pd.read_parquet(predictions_dir / f"normal__{client.model_name}__persona.parquet")

        print(f"\n=== [B7 {client.model_name}] {len(profiles_df)} clients appariés, K={n_samples} ===")
        scrambled_texts = {int(r["customer_id"]): format_scrambled_profile(r) for r in profiles_df.to_dict(orient="records")}
        scr_df = await _run_variant(
            profiles_df=profiles_df,
            client=client,
            experiment="scrambled",
            prompt_version="v1_scrambled",
            prompt_mode="tabular",
            texts_by_cid=scrambled_texts,
            emails_by_arm=scrambled_emails,
            n_samples=n_samples,
            temperature=0.2 if n_samples == 1 else 0.7,
            ckpt_path=ckpt_dir / f"b7_scrambled__{client.model_name}__n{len(profiles_df)}_k{n_samples}_s{seed}.jsonl",
            predictions_dir=predictions_dir,
            chunk_size=eff_chunk,
        )
        comp_rows.append(_compare_to_normal(normal_df, scr_df, profiles_df, client.model_name, "scrambled"))

        v2_personas = await PopulationAgent().generate_personas(
            profiles_df=profiles_df,
            client=client,
            prompt_version="v2",
            prompt_mode="persona",
            cache_path=ckpt_dir / f"personas__{client.model_name}__v2__persona.jsonl",
            chunk_size=eff_chunk if backend == "colab_vllm" else 25,
        )
        v2_texts = {cid: rec.persona_text for cid, rec in v2_personas.items()}
        v2_df = await _run_variant(
            profiles_df=profiles_df,
            client=client,
            experiment="prompt_v2",
            prompt_version="v2",
            prompt_mode="persona",
            texts_by_cid=v2_texts,
            emails_by_arm=v2_emails,
            n_samples=n_samples,
            temperature=0.2 if n_samples == 1 else 0.7,
            ckpt_path=ckpt_dir / f"b7_prompt_v2__{client.model_name}__n{len(profiles_df)}_k{n_samples}_s{seed}.jsonl",
            predictions_dir=predictions_dir,
            chunk_size=eff_chunk,
        )
        comp_rows.append(_compare_to_normal(normal_df, v2_df, profiles_df, client.model_name, "prompt_v2"))

    comp_df = pd.DataFrame(comp_rows)
    audit_dir.mkdir(parents=True, exist_ok=True)
    comp_csv = audit_dir / "b7_robustness_comparison.csv"
    report_md = audit_dir / "b7_robustness_report.md"
    comp_df.to_csv(comp_csv, index=False)
    _write_b7_markdown(comp_df, report_md)
    print(f"\nB7 terminé en {time.perf_counter() - t0:.1f}s -> {comp_csv} | {report_md}")
    return {"comparison_df": comp_df, "comparison_csv_path": comp_csv, "report_md_path": report_md}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B7 contamination and prompt sensitivity tests.")
    parser.add_argument("--models", nargs="+", default=["qwen2.5-3b", "qwen2.5-7b"])
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--n-customers", type=int, default=80)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(
        run_b7_robustness(
            models=args.models,
            backend=args.backend,
            n_customers=args.n_customers,
            n_samples=args.n_samples,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
