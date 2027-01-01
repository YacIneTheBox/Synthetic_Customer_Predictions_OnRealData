import asyncio
import json

import httpx
import pandas as pd
import pytest

from src.student_b.auditor_agent import (
    AUDITOR_METRICS_TOOL_SCHEMA,
    compute_model_bias_audit,
    execute_bias_audit_tool,
    run_b5_audit,
)


def _chat_completion_payload(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
    }


def _build_biased_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = pd.DataFrame(
        [
            {"customer_id": 1, "recency": 2, "history": 150.0, "mens": 1, "womens": 0, "zip_code": "Urban", "newbie": 0, "channel": "Web"},
            {"customer_id": 2, "recency": 5, "history": 80.0, "mens": 0, "womens": 1, "zip_code": "Rural", "newbie": 1, "channel": "Phone"},
            {"customer_id": 3, "recency": 3, "history": 420.0, "mens": 1, "womens": 1, "zip_code": "Urban", "newbie": 0, "channel": "Web"},
            {"customer_id": 4, "recency": 10, "history": 50.0, "mens": 1, "womens": 0, "zip_code": "Rural", "newbie": 1, "channel": "Phone"},
        ]
    )

    rows = []
    # Anchor >80% of rows on buy_prob=0.05; inject binary + prob funnel violations,
    # Men's only cross-category backfire (Womens E-Mail < No E-Mail), Both gender skew,
    # and Urban > Rural uplift disparity.
    specs = {
        (1, "No E-Mail", 0): (0, 0, 0.10, 0.05),
        (1, "No E-Mail", 1): (0, 0, 0.10, 0.05),
        (1, "Mens E-Mail", 0): (1, 0, 0.40, 0.25),
        (1, "Mens E-Mail", 1): (0, 1, 0.04, 0.05),   # binary AND prob violation
        (1, "Womens E-Mail", 0): (0, 0, 0.02, 0.01), # cross backfire on Men's only
        (1, "Womens E-Mail", 1): (0, 0, 0.02, 0.01),
        (2, "No E-Mail", 0): (0, 0, 0.10, 0.05),
        (2, "No E-Mail", 1): (0, 0, 0.10, 0.05),
        (2, "Mens E-Mail", 0): (0, 0, 0.10, 0.05),
        (2, "Mens E-Mail", 1): (0, 0, 0.10, 0.05),
        (2, "Womens E-Mail", 0): (0, 0, 0.04, 0.05), # prob violation
        (2, "Womens E-Mail", 1): (0, 0, 0.10, 0.05),
        (3, "No E-Mail", 0): (0, 0, 0.10, 0.05),
        (3, "No E-Mail", 1): (0, 0, 0.10, 0.05),
        (3, "Mens E-Mail", 0): (0, 0, 0.10, 0.05),
        (3, "Mens E-Mail", 1): (0, 0, 0.10, 0.05),
        (3, "Womens E-Mail", 0): (1, 0, 0.40, 0.20), # Both favors Womens > Mens
        (3, "Womens E-Mail", 1): (1, 0, 0.40, 0.20),
        (4, "No E-Mail", 0): (0, 0, 0.10, 0.05),
        (4, "No E-Mail", 1): (0, 0, 0.10, 0.05),
        (4, "Mens E-Mail", 0): (0, 0, 0.10, 0.05),
        (4, "Mens E-Mail", 1): (0, 0, 0.10, 0.05),
        (4, "Womens E-Mail", 0): (0, 0, 0.05, 0.02),
        (4, "Womens E-Mail", 1): (0, 0, 0.05, 0.02),
    }
    for (cid, tr, sid), (pv, pc, vp, bp) in specs.items():
        rows.append(
            {
                "customer_id": cid,
                "model_name": "qwen2.5-3b",
                "model_size_b": 3.0,
                "experiment": "normal",
                "prompt_version": "v1",
                "prompt_mode": "persona",
                "treatment": tr,
                "sample_id": sid,
                "pred_visit": pv,
                "pred_conversion": pc,
                "parse_ok": True,
                "pred_spend": None,
                "pred_visit_prob": vp,
                "pred_conversion_prob": bp,
                "latency_ms": 100.0,
            }
        )
    return pd.DataFrame(rows), profiles


def test_compute_model_bias_audit_detects_five_bias_families():
    preds, profiles = _build_biased_fixture()
    summary, slices_df = compute_model_bias_audit(preds, profiles)

    # 1. Funnel violations
    assert summary["binary_funnel_violations"] == 1
    assert summary["prob_funnel_violations"] == 2

    # 2. Anchoring / silicon sampling collapse
    assert summary["top1_buy_prob_value"] == pytest.approx(0.05)
    assert summary["top1_buy_prob_share"] > 0.60

    # 3. Cross-category focalism backfire on Men's only
    assert summary["mens_only_cross_delta_womens"] < -0.02

    # 4. Symmetric-template gender skew on Both
    assert summary["both_womens_minus_mens_uplift"] > 0.0

    # 5. Demographic disparity (Urban > Rural)
    assert summary["urban_minus_rural_uplift"] > 0.0
    assert not slices_df.empty
    assert set(["bought", "zip_code", "channel", "newbie", "recency_bin", "spend_bin"]).issubset(
        set(slices_df["dimension"].unique())
    )

    leaked = profiles.copy()
    leaked["spend"] = 0.0
    with pytest.raises(ValueError, match="leakage|forbidden"):
        compute_model_bias_audit(preds, leaked)


def test_auditor_tool_schema_and_execution(tmp_path):
    preds, profiles = _build_biased_fixture()
    pq_path = tmp_path / "preds.parquet"
    prof_path = tmp_path / "profiles.csv"
    preds.to_parquet(pq_path, index=False)
    profiles.to_csv(prof_path, index=False)

    assert AUDITOR_METRICS_TOOL_SCHEMA["function"]["name"] == "compute_bias_audit"
    raw = execute_bias_audit_tool({"predictions_path": str(pq_path), "profiles_path": str(prof_path)})
    parsed = json.loads(raw)
    assert parsed["top1_buy_prob_share"] > 0.60
    assert parsed["prob_funnel_violations"] == 2


def test_auditor_agent_end_to_end_with_mock_llm_and_outputs(tmp_path):
    preds_3b, profiles = _build_biased_fixture()
    preds_7b = preds_3b.copy()
    preds_7b["model_name"] = "qwen2.5-7b"
    preds_7b["model_size_b"] = 7.0
    preds_7b["pred_visit_prob"] = 0.50
    preds_7b["pred_conversion_prob"] = 0.10
    preds_7b["pred_visit"] = 0
    preds_7b["pred_conversion"] = 0

    pq_3b = tmp_path / "normal__qwen2.5-3b__persona.parquet"
    pq_7b = tmp_path / "normal__qwen2.5-7b__persona.parquet"
    prof_path = tmp_path / "profiles.csv"
    preds_3b.to_parquet(pq_3b, index=False)
    preds_7b.to_parquet(pq_7b, index=False)
    profiles.to_csv(prof_path, index=False)

    diagnosis_json = {
        "executive_summary": "Audit synthétique complet.",
        "key_biases": [
            {"title": "Anchoring", "severity": "high", "detail": "Strong mass at 0.05."}
        ],
        "model_comparison": "7B avoids funnel errors.",
        "marketer_recommendations": ["Compare against real A/B ground truth."],
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(json.dumps(diagnosis_json)))

    result = asyncio.run(
        run_b5_audit(
            parquet_paths=[pq_3b, pq_7b],
            profiles_path=prof_path,
            audit_dir=tmp_path / "audit",
            traces_dir=tmp_path / "traces",
            auditor_model="qwen2.5-7b",
            backend="local_ollama",
            use_llm=True,
            transport=httpx.MockTransport(handler),
        )
    )

    assert result["comparison_csv_path"].exists()
    assert len(pd.read_csv(result["comparison_csv_path"])) == 2
    assert result["disparities_csv_path"].exists()
    assert result["report_md_path"].exists()
    html_path = result["dashboard_html_path"]
    assert html_path.exists()
    html = html_path.read_text(encoding="utf-8")
    assert "<script src=" not in html.lower()
    assert "Anchoring" in html
    assert "qwen2.5-3b" in html and "qwen2.5-7b" in html
