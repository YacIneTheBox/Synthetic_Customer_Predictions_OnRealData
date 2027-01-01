import asyncio
import json

import httpx
import pandas as pd
import pytest

from src.shared.schema_bridge import to_student_a_predictions, validate_option1_predictions
from src.student_b.customer_agent import CustomerAgent
from src.student_b.inference_client import AsyncInferenceClient
from src.student_b.pipeline_b3 import run_b3_pipeline
from src.student_b.population_agent import PopulationAgent
from src.student_b.profile_sampler import (
    SAMPLE_PROFILES_TOOL_SCHEMA,
    assert_no_outcome_leakage,
    sample_customer_profiles,
)
from src.student_b.trace_viewer import generate_inspector_html


def _chat_completion_payload(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
    }


def _mini_profiles(n: int = 3) -> pd.DataFrame:
    rows = [
        {
            "customer_id": 101,
            "recency": 2,
            "history": 240.50,
            "mens": 1,
            "womens": 0,
            "zip_code": "Suburban",
            "newbie": 0,
            "channel": "Web",
        },
        {
            "customer_id": 202,
            "recency": 8,
            "history": 85.00,
            "mens": 0,
            "womens": 1,
            "zip_code": "Urban",
            "newbie": 1,
            "channel": "Phone",
        },
        {
            "customer_id": 303,
            "recency": 4,
            "history": 520.00,
            "mens": 1,
            "womens": 1,
            "zip_code": "Rural",
            "newbie": 0,
            "channel": "Multichannel",
        },
        {
            "customer_id": 404,
            "recency": 11,
            "history": 45.99,
            "mens": 1,
            "womens": 0,
            "zip_code": "Urban",
            "newbie": 1,
            "channel": "Web",
        },
    ]
    return pd.DataFrame(rows[:n])


# ---------- Profile sampler & anti-leakage ----------


def test_profile_sampler_is_deterministic_and_blocks_leakage():
    s1 = sample_customer_profiles(n=10, seed=42)
    s2 = sample_customer_profiles(n=10, seed=42)

    assert len(s1) == 10
    assert list(s1.columns) == [
        "customer_id",
        "recency",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
    ]
    pd.testing.assert_frame_equal(s1, s2)

    with pytest.raises(ValueError, match="leakage|forbidden"):
        assert_no_outcome_leakage({"customer_id": 1, "spend": 10.0})
    with pytest.raises(ValueError, match="leakage|forbidden"):
        assert_no_outcome_leakage({"customer_id": 1, "visit": 0})
    assert SAMPLE_PROFILES_TOOL_SCHEMA["function"]["name"] == "sample_customer_profiles"


# ---------- Population agent & caching ----------


def test_population_agent_generates_and_caches_personas(tmp_path):
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                json.dumps({"persona": f"You are shopper #{calls}, grounded in past orders."})
            ),
        )

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        transport=httpx.MockTransport(handler),
    )
    agent = PopulationAgent()
    profiles = _mini_profiles(3)
    cache_path = tmp_path / "personas.jsonl"

    first = asyncio.run(
        agent.generate_personas(
            profiles,
            client,
            prompt_version="v1",
            prompt_mode="persona",
            cache_path=cache_path,
        )
    )
    assert calls == 3
    assert set(first.keys()) == {101, 202, 303}
    assert all(rec.parse_ok for rec in first.values())
    assert cache_path.exists()

    second = asyncio.run(
        agent.generate_personas(
            profiles,
            client,
            prompt_version="v1",
            prompt_mode="persona",
            cache_path=cache_path,
        )
    )
    assert calls == 3
    assert second == first

    tabular = asyncio.run(
        agent.generate_personas(
            profiles,
            client,
            prompt_version="v1",
            prompt_mode="tabular",
        )
    )
    assert calls == 3
    assert all(rec.prompt_mode == "tabular" and rec.latency_ms == 0.0 for rec in tabular.values())
    assert "$240.50" in tabular[101].persona_text


# ---------- Customer agent ----------


def test_customer_agent_preserves_raw_inconsistency_and_matches_schema():
    from src.student_a.marketer import choose_customers

    call_idx = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            content = json.dumps(
                {"reason": "Impulse order", "pred_visit": 0, "pred_conversion": 1}
            )
        elif call_idx == 5:
            content = "oops not json"
        else:
            content = json.dumps(
                {"reason": "Relevant collection", "pred_visit": 1, "pred_conversion": 0}
            )
        return httpx.Response(200, json=_chat_completion_payload(content))

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        max_concurrency=1,
        transport=httpx.MockTransport(handler),
    )
    profiles = _mini_profiles(2)
    personas = asyncio.run(
        PopulationAgent().generate_personas(profiles, client, prompt_mode="tabular")
    )
    agent = CustomerAgent()
    df, reasons = asyncio.run(
        agent.simulate_responses(
            profiles_df=profiles,
            personas=personas,
            client=client,
            experiment="sample_test",
            prompt_version="v1",
            prompt_mode="persona",
            n_samples=2,
            reason_mode="first_sample",
            chunk_size=12,
        )
    )

    assert len(df) == 12
    validate_option1_predictions(df)

    inconsistent = df[(df["pred_visit"] == 0) & (df["pred_conversion"] == 1)]
    assert len(inconsistent) == 1
    assert bool(inconsistent.iloc[0]["parse_ok"]) is True

    bad_rows = df[~df["parse_ok"]]
    assert len(bad_rows) == 1
    assert pd.isna(bad_rows.iloc[0]["pred_visit"])
    assert pd.isna(bad_rows.iloc[0]["pred_conversion"])

    assert len(reasons) >= 4
    assert "Impulse order" in reasons.values()
    assert "Relevant collection" in reasons.values()

    student_a_df = to_student_a_predictions(df)
    chosen = choose_customers(student_a_df, budget=0.50)
    assert len(chosen) == 1


# ---------- Trace viewer HTML ----------


def test_trace_viewer_generates_self_contained_html(tmp_path):
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompt = body["messages"][-1]["content"]
        if "persona" in body["messages"][0]["content"].lower() and '"persona"' in body["messages"][0]["content"]:
            return httpx.Response(
                200,
                json=_chat_completion_payload('{"persona": "You are a suburban web shopper."}'),
            )
        content = '{"reason": "Matches men apparel interest", "pred_visit": 1, "pred_conversion": 0}'
        if "No promotional e-mail" in prompt:
            content = '{"reason": "No email received", "pred_visit": 0, "pred_conversion": 0}'
        return httpx.Response(200, json=_chat_completion_payload(content))

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        transport=httpx.MockTransport(handler),
    )
    profiles = _mini_profiles(2)
    personas = asyncio.run(PopulationAgent().generate_personas(profiles, client))
    preds, reasons = asyncio.run(
        CustomerAgent().simulate_responses(profiles, personas, client, n_samples=2)
    )

    output_html = tmp_path / "inspector.html"
    generated = generate_inspector_html(profiles, personas, preds, reasons, output_html)
    assert generated == output_html
    assert output_html.exists()

    html = output_html.read_text(encoding="utf-8")
    assert "<script src=" not in html.lower()
    for label in ["Étape 1", "Étape 2", "Étape 3", "Étape 4", "Étape 5"]:
        assert label in html
    assert "101" in html
    assert "You are a suburban web shopper." in html
    assert "Discover This Season's New Men's Collection" in html
    assert "Matches men apparel interest" in html


# ---------- End-to-end B3 pipeline ----------


def test_end_to_end_b3_pipeline_with_mock_transport(tmp_path):
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if '"persona"' in body["messages"][0]["content"]:
            return httpx.Response(
                200,
                json=_chat_completion_payload('{"persona": "You are a careful shopper."}'),
            )
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                '{"reason": "Checking new arrivals", "pred_visit": 1, "pred_conversion": 0}'
            ),
        )

    pred_dir = tmp_path / "predictions"
    trace_dir = tmp_path / "traces"
    result = asyncio.run(
        run_b3_pipeline(
            model_key="qwen2.5-3b",
            backend="local_ollama",
            n_customers=4,
            n_samples=2,
            seed=42,
            experiment="sample_4",
            prompt_version="v1",
            prompt_mode="persona",
            reason_mode="first_sample",
            show_samples=1,
            predictions_dir=pred_dir,
            traces_dir=trace_dir,
            transport=httpx.MockTransport(handler),
        )
    )

    for key in ["parquet_path", "csv_path", "persona_cache_path", "inspector_html_path"]:
        path = result[key]
        assert path.exists()
        assert path.stat().st_size > 0
    assert len(pd.read_parquet(result["parquet_path"])) == 24
    assert len(pd.read_csv(result["csv_path"])) == 12
