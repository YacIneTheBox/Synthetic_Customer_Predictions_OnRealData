"""Customer agent: simulates 2-week visit and purchase reactions to rendered e-mails."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from src.shared.schema_bridge import OPTIONAL_COLS, REQUIRED_COLS, validate_option1_predictions
from src.student_b.email_renderer import RenderedEmail, render_email
from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.population_agent import PersonaRecord
from src.student_b.profile_sampler import assert_no_outcome_leakage

TREATMENTS: tuple[str, ...] = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")


def build_customer_messages(
    persona_text: str,
    rendered_email: RenderedEmail,
    include_reason: bool = False,
    include_probs: bool = False,
) -> list[dict[str, str]]:
    if include_probs and include_reason:
        json_spec = (
            '{"reason": "short 1-sentence reason (max 15 words)", '
            '"visit_prob": 0.00 to 1.00, "buy_prob": 0.00 to 1.00, '
            '"pred_visit": 0 or 1, "pred_conversion": 0 or 1}'
        )
    elif include_probs:
        json_spec = (
            '{"visit_prob": 0.00 to 1.00, "buy_prob": 0.00 to 1.00, '
            '"pred_visit": 0 or 1, "pred_conversion": 0 or 1}'
        )
    elif include_reason:
        json_spec = (
            '{"reason": "short 1-sentence reason (max 15 words)", '
            '"pred_visit": 0 or 1, "pred_conversion": 0 or 1}'
        )
    else:
        json_spec = '{"pred_visit": 0 or 1, "pred_conversion": 0 or 1}'

    if rendered_email.has_email:
        email_block = f"E-mail received at the start of the two-week window:\n{rendered_email.to_prompt_text()}"
    else:
        email_block = f"Communication status for the two-week window:\n{rendered_email.to_prompt_text()}"

    return [
        {
            "role": "system",
            "content": (
                "You are role-playing a real retail customer over a two-week window. "
                "Decide realistically based on your past shopping habits, budget, recency, "
                "preferred channel, and whether the merchandise matches what you buy. "
                "In everyday life, most promotional e-mails are ignored without a visit, and "
                "placing an order is a much stronger commitment than browsing. "
                "Note that placing an order requires visiting or contacting the store. "
                f"Respond ONLY with valid JSON: {json_spec}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Your customer profile:\n{persona_text}\n\n"
                f"{email_block}\n\n"
                "During the next two weeks, do you visit the store website (pred_visit: 0 or 1) "
                "and do you actually place a purchase order (pred_conversion: 0 or 1)?"
            ),
        },
    ]


def _parse_binary(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str) and value.strip() in ("0", "1"):
        return int(value.strip())
    return None


def _parse_prob(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        prob = float(value)
    except (TypeError, ValueError):
        return None
    if 0.0 <= prob <= 1.0:
        return prob
    return None


def parse_customer_decision(
    parsed_json: dict[str, Any] | None,
) -> tuple[int | None, int | None, str | None, bool]:
    if not isinstance(parsed_json, dict):
        return None, None, None, False
    pv = _parse_binary(parsed_json.get("pred_visit"))
    pc = _parse_binary(parsed_json.get("pred_conversion"))
    raw_reason = parsed_json.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    if pv is None or pc is None:
        return None, None, reason, False
    # Preserve raw parsed values even when pred_visit == 0 and pred_conversion == 1 (for Auditor B5).
    return pv, pc, reason, True


def parse_customer_decision_with_probs(
    parsed_json: dict[str, Any] | None,
) -> tuple[int | None, int | None, float | None, float | None, str | None, bool]:
    pv, pc, reason, ok = parse_customer_decision(parsed_json)
    if not isinstance(parsed_json, dict):
        return pv, pc, None, None, reason, ok
    v_prob = _parse_prob(parsed_json.get("visit_prob", parsed_json.get("pred_visit_prob")))
    b_prob = _parse_prob(parsed_json.get("buy_prob", parsed_json.get("pred_conversion_prob")))
    return pv, pc, v_prob, b_prob, reason, ok


class CustomerAgent:
    async def simulate_responses(
        self,
        profiles_df: pd.DataFrame,
        personas: Mapping[int, PersonaRecord],
        client: AsyncInferenceClient,
        experiment: str = "sample_100",
        prompt_version: str = "v1",
        prompt_mode: str = "persona",
        n_samples: int = 2,
        reason_mode: str = "first_sample",
        include_probs: bool = False,
        treatments: Sequence[str] = TREATMENTS,
        chunk_size: int = 60,
        on_progress: Callable[[int, int, list[dict[str, Any]]], None] | None = None,
    ) -> tuple[pd.DataFrame, dict[tuple[int, str, int], str]]:
        assert_no_outcome_leakage(profiles_df)
        if reason_mode not in {"first_sample", "all", "none"}:
            raise ValueError(
                f"Invalid reason_mode {reason_mode!r}. Expected 'first_sample', 'all', or 'none'."
            )

        rendered_by_arm = {arm: render_email(arm, version=prompt_version) for arm in treatments}
        all_requests: list[InferenceRequest] = []
        for rec in profiles_df.to_dict(orient="records"):
            cid = int(rec["customer_id"])
            if cid not in personas:
                raise KeyError(f"Missing persona for customer_id={cid}.")
            persona_text = personas[cid].persona_text
            for arm in treatments:
                rendered = rendered_by_arm[arm]
                for sample_id in range(n_samples):
                    include_reason = (reason_mode == "all") or (
                        reason_mode == "first_sample" and sample_id == 0
                    )
                    all_requests.append(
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

        rows: list[dict[str, Any]] = []
        reasons: dict[tuple[int, str, int], str] = {}
        total = len(all_requests)

        for start in range(0, total, chunk_size):
            chunk = all_requests[start : start + chunk_size]
            responses = await client.run_batch(chunk)
            for resp in responses:
                cid = int(resp.metadata["customer_id"])
                treatment = str(resp.metadata["treatment"])
                sample_id = int(resp.metadata["sample_id"])
                pv, pc, v_prob, b_prob, reason, decision_ok = parse_customer_decision_with_probs(
                    resp.parsed_json if resp.parse_ok else None
                )
                if reason is not None:
                    reasons[(cid, treatment, sample_id)] = reason
                rows.append(
                    {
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
                        "parse_ok": bool(resp.parse_ok and decision_ok),
                        "pred_spend": None,
                        "pred_visit_prob": v_prob if include_probs else None,
                        "pred_conversion_prob": b_prob if include_probs else None,
                        "latency_ms": float(resp.latency_ms),
                    }
                )
            if on_progress:
                on_progress(len(rows), total, rows)

        df = pd.DataFrame(rows, columns=REQUIRED_COLS + OPTIONAL_COLS)
        df["pred_visit"] = pd.Series(df["pred_visit"], dtype="Int8")
        df["pred_conversion"] = pd.Series(df["pred_conversion"], dtype="Int8")
        df["pred_visit_prob"] = pd.to_numeric(df["pred_visit_prob"], errors="coerce").astype("Float32")
        df["pred_conversion_prob"] = pd.to_numeric(df["pred_conversion_prob"], errors="coerce").astype("Float32")
        df["parse_ok"] = df["parse_ok"].astype(bool)
        validate_option1_predictions(df)
        return df, reasons
