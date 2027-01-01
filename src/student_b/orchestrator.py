"""B4 resumable multi-model orchestrator for 5,000+ synthetic customer campaigns."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.shared.paths import PREDICTIONS_DIR, TEST_PROFILES, TRACES_DIR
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
from src.student_b.email_renderer import render_email
from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.population_agent import PopulationAgent
from src.student_b.profile_sampler import sample_customer_profiles
from src.student_b.trace_viewer import generate_inspector_html


def _checkpoint_path(
    checkpoint_dir: Path,
    experiment: str,
    model_key: str,
    prompt_version: str,
    prompt_mode: str,
    n_customers: int,
    n_samples: int,
    seed: int,
) -> Path:
    return (
        checkpoint_dir
        / f"{experiment}__{model_key}__{prompt_version}__{prompt_mode}__n{n_customers}_k{n_samples}_s{seed}.jsonl"
    )


def _load_checkpoint(
    path: Path,
) -> tuple[dict[tuple[int, str, int], dict[str, Any]], dict[tuple[int, str, int], str]]:
    rows_by_key: dict[tuple[int, str, int], dict[str, Any]] = {}
    reasons: dict[tuple[int, str, int], str] = {}
    if not path.exists():
        return rows_by_key, reasons
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not item.get("parse_ok", False):
                continue
            reason = item.pop("reason", None)
            key = (int(item["customer_id"]), str(item["treatment"]), int(item["sample_id"]))
            rows_by_key[key] = item
            if isinstance(reason, str) and reason.strip():
                reasons[key] = reason.strip()
    return rows_by_key, reasons


def _append_checkpoint(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def _format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m{rem:02d}s" if hrs else f"{mins:02d}m{rem:02d}s"


async def run_single_model_campaign(
    profiles_df: pd.DataFrame,
    model_key: str,
    backend: str = "local_ollama",
    base_url: str | None = None,
    n_samples: int = 3,
    seed: int = 42,
    experiment: str = "normal",
    prompt_version: str = "v1",
    prompt_mode: str = "persona",
    reason_mode: str = "all",
    include_probs: bool = True,
    inspector_limit: int = 200,
    resume: bool = True,
    predictions_dir: Path = PREDICTIONS_DIR,
    traces_dir: Path = TRACES_DIR,
    checkpoint_dir: Path | None = None,
    chunk_size: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    if reason_mode not in {"first_sample", "all", "none"}:
        raise ValueError(
            f"Invalid reason_mode {reason_mode!r}. Expected 'first_sample', 'all', or 'none'."
        )

    t0 = time.perf_counter()
    n_customers = len(profiles_df)
    run_slug = f"{experiment}__{model_key}__{prompt_mode}"
    ckpt_dir = checkpoint_dir or (traces_dir / "checkpoints")
    ckpt_path = _checkpoint_path(
        ckpt_dir, experiment, model_key, prompt_version, prompt_mode, n_customers, n_samples, seed
    )
    persona_cache_path = ckpt_dir / f"personas__{model_key}__{prompt_version}__{prompt_mode}.jsonl"
    inspector_html_path = traces_dir / f"{run_slug}_inspector.html"
    effective_chunk = chunk_size or (240 if backend == "colab_vllm" else 60)

    client = AsyncInferenceClient(
        model_key=model_key,
        backend=backend,
        base_url=base_url,
        transport=transport,
    )

    print(
        f"\n=== [{client.model_name}] backend={backend} | {n_customers} clients × "
        f"{len(TREATMENTS)} bras × {n_samples} tirages (reason={reason_mode}, probs={include_probs}) ==="
    )

    personas = await PopulationAgent().generate_personas(
        profiles_df=profiles_df,
        client=client,
        prompt_version=prompt_version,
        prompt_mode=prompt_mode,
        cache_path=persona_cache_path,
        chunk_size=effective_chunk if backend == "colab_vllm" else 25,
        on_progress=lambda done, total, cached: print(
            f"  [Personas] {done}/{total} prêts (cache={cached})", flush=True
        ),
    )

    existing_rows, reasons = _load_checkpoint(ckpt_path) if resume else ({}, {})
    if existing_rows:
        print(f"  [Checkpoint] {len(existing_rows)} tirages déjà validés chargés depuis {ckpt_path}")

    rendered_by_arm = {arm: render_email(arm, version=prompt_version) for arm in TREATMENTS}
    pending_requests: list[InferenceRequest] = []
    for rec in profiles_df.to_dict(orient="records"):
        cid = int(rec["customer_id"])
        persona_text = personas[cid].persona_text
        for arm in TREATMENTS:
            rendered = rendered_by_arm[arm]
            for sample_id in range(n_samples):
                if (cid, rendered.treatment, sample_id) in existing_rows:
                    continue
                include_reason = (reason_mode == "all") or (
                    reason_mode == "first_sample" and sample_id == 0
                )
                pending_requests.append(
                    InferenceRequest(
                        messages=build_customer_messages(
                            persona_text=persona_text,
                            rendered_email=rendered,
                            include_reason=include_reason,
                            include_probs=include_probs,
                        ),
                        metadata={
                            "customer_id": cid,
                            "treatment": rendered.treatment,
                            "sample_id": sample_id,
                        },
                        temperature=0.7,
                        max_tokens=110 if (include_probs or include_reason) else 32,
                        json_mode=True,
                    )
                )

    total_expected = n_customers * len(TREATMENTS) * n_samples
    all_rows_by_key: dict[tuple[int, str, int], dict[str, Any]] = dict(existing_rows)
    t_sim = time.perf_counter()
    new_processed = 0

    for start in range(0, len(pending_requests), effective_chunk):
        chunk = pending_requests[start : start + effective_chunk]
        responses = await client.run_batch(chunk)
        ckpt_batch: list[dict[str, Any]] = []
        for resp in responses:
            cid = int(resp.metadata["customer_id"])
            treatment = str(resp.metadata["treatment"])
            sample_id = int(resp.metadata["sample_id"])
            pv, pc, v_prob, b_prob, reason, decision_ok = parse_customer_decision_with_probs(
                resp.parsed_json if resp.parse_ok else None
            )
            parse_ok = bool(resp.parse_ok and decision_ok)
            key = (cid, treatment, sample_id)
            row = {
                "customer_id": cid,
                "model_name": resp.model_name,
                "model_size_b": float(resp.model_size_b),
                "experiment": experiment,
                "prompt_version": prompt_version,
                "prompt_mode": prompt_mode,
                "treatment": treatment,
                "sample_id": sample_id,
                "pred_visit": pv,
                "pred_conversion": pc,
                "parse_ok": parse_ok,
                "pred_spend": None,
                "pred_visit_prob": v_prob if include_probs else None,
                "pred_conversion_prob": b_prob if include_probs else None,
                "latency_ms": float(resp.latency_ms),
            }
            all_rows_by_key[key] = row
            if reason is not None:
                reasons[key] = reason
            if parse_ok:
                ckpt_entry = dict(row)
                if reason is not None:
                    ckpt_entry["reason"] = reason
                ckpt_batch.append(ckpt_entry)

        _append_checkpoint(ckpt_path, ckpt_batch)
        new_processed += len(responses)
        elapsed = max(time.perf_counter() - t_sim, 1e-6)
        rate = new_processed / elapsed
        remaining = len(pending_requests) - new_processed
        eta = _format_eta(remaining / max(rate, 1e-6))
        ok_vals = [r for r in all_rows_by_key.values() if r["parse_ok"]]
        ok_pct = len(ok_vals) / max(len(all_rows_by_key), 1)
        incons = sum(1 for r in ok_vals if r["pred_conversion"] == 1 and r["pred_visit"] == 0)
        arm_buy = []
        for arm in TREATMENTS:
            sub = [r for r in ok_vals if r["treatment"] == arm]
            if sub:
                vals = [
                    r["pred_conversion_prob"] if (include_probs and r["pred_conversion_prob"] is not None) else r["pred_conversion"]
                    for r in sub
                ]
                arm_buy.append(f"{arm.split()[0]}={sum(vals)/len(vals):.1%}")
        print(
            f"  [Sim] {len(all_rows_by_key)}/{total_expected} | {rate:.1f} req/s | ETA {eta} | "
            f"ok={ok_pct:.1%} | buy>visit={incons} | p_buy: {' '.join(arm_buy)}",
            flush=True,
        )

    df = pd.DataFrame(list(all_rows_by_key.values()), columns=REQUIRED_COLS + OPTIONAL_COLS)
    df["pred_visit"] = pd.Series(df["pred_visit"], dtype="Int8")
    df["pred_conversion"] = pd.Series(df["pred_conversion"], dtype="Int8")
    df["pred_visit_prob"] = pd.to_numeric(df["pred_visit_prob"], errors="coerce").astype("Float32")
    df["pred_conversion_prob"] = pd.to_numeric(df["pred_conversion_prob"], errors="coerce").astype("Float32")
    df["parse_ok"] = df["parse_ok"].astype(bool)
    df = df.sort_values(["customer_id", "treatment", "sample_id"]).reset_index(drop=True)
    validate_option1_predictions(df)

    method_name = f"{experiment}_{model_key}"
    parquet_path, csv_path = save_predictions_bundle(
        df,
        method_name=method_name,
        predictions_dir=predictions_dir,
        parquet_filename=f"{run_slug}.parquet",
        use_probs=include_probs,
    )
    generate_inspector_html(
        profiles_df=profiles_df,
        personas=personas,
        predictions_df=df,
        reasons=reasons,
        output_path=inspector_html_path,
        prompt_version=prompt_version,
        max_customers=inspector_limit,
    )

    wall_s = time.perf_counter() - t0
    ok_df = df[df["parse_ok"]]
    inconsistencies = int(((ok_df["pred_conversion"] == 1) & (ok_df["pred_visit"] == 0)).sum())
    parse_ok_rate = float(df["parse_ok"].mean())
    print(
        f"  -> Terminé en {wall_s:.1f}s | parse_ok={parse_ok_rate:.1%} | "
        f"buy>visit={inconsistencies} | nouveaux appels={new_processed}"
    )
    print(f"     Parquet : {parquet_path}")
    print(f"     CSV A   : {csv_path}")
    print(f"     HTML    : {inspector_html_path}")

    return {
        "model_key": model_key,
        "parquet_path": parquet_path,
        "csv_path": csv_path,
        "checkpoint_path": ckpt_path,
        "persona_cache_path": persona_cache_path,
        "inspector_html_path": inspector_html_path,
        "parse_ok_rate": parse_ok_rate,
        "inconsistencies": inconsistencies,
        "new_calls": new_processed,
        "wall_s": wall_s,
    }


async def run_campaign(
    models: Sequence[str] = ("qwen2.5-3b", "qwen2.5-7b"),
    backend: str = "local_ollama",
    base_url: str | None = None,
    n_customers: int = 5000,
    n_samples: int = 3,
    seed: int = 42,
    experiment: str = "normal",
    prompt_version: str = "v1",
    prompt_mode: str = "persona",
    reason_mode: str = "all",
    include_probs: bool = True,
    inspector_limit: int = 200,
    resume: bool = True,
    profiles_path: Path = TEST_PROFILES,
    predictions_dir: Path = PREDICTIONS_DIR,
    traces_dir: Path = TRACES_DIR,
    checkpoint_dir: Path | None = None,
    chunk_size: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    profiles_df = sample_customer_profiles(n=n_customers, seed=seed, profiles_path=profiles_path)
    results = []
    for model_key in models:
        res = await run_single_model_campaign(
            profiles_df=profiles_df,
            model_key=model_key,
            backend=backend,
            base_url=base_url,
            n_samples=n_samples,
            seed=seed,
            experiment=experiment,
            prompt_version=prompt_version,
            prompt_mode=prompt_mode,
            reason_mode=reason_mode,
            include_probs=include_probs,
            inspector_limit=inspector_limit,
            resume=resume,
            predictions_dir=predictions_dir,
            traces_dir=traces_dir,
            checkpoint_dir=checkpoint_dir,
            chunk_size=chunk_size,
            transport=transport,
        )
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B4 resumable multi-model campaign.")
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--models", nargs="+", default=["qwen2.5-3b", "qwen2.5-7b"])
    parser.add_argument("--n-customers", type=int, default=5000)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment", default="normal")
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--prompt-mode", default="persona", choices=["persona", "tabular"])
    parser.add_argument("--reason-mode", default="all", choices=["all", "first_sample", "none"])
    parser.add_argument("--no-probs", action="store_true")
    parser.add_argument("--inspector-limit", type=int, default=200)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        run_campaign(
            models=args.models,
            backend=args.backend,
            base_url=args.base_url,
            n_customers=args.n_customers,
            n_samples=args.n_samples,
            seed=args.seed,
            experiment=args.experiment,
            prompt_version=args.prompt_version,
            prompt_mode=args.prompt_mode,
            reason_mode=args.reason_mode,
            include_probs=not args.no_probs,
            inspector_limit=args.inspector_limit,
            resume=not args.no_resume,
            predictions_dir=args.predictions_dir,
            checkpoint_dir=args.checkpoint_dir,
        )
    )


if __name__ == "__main__":
    main()
