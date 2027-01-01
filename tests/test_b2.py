import asyncio
import json

import httpx
import pandas as pd
import pytest

from src.student_b.email_renderer import (
    EMAIL_RENDERER_TOOL_SCHEMA,
    execute_render_email_tool,
    render_email,
)
from src.student_b.inference_client import (
    AsyncInferenceClient,
    InferenceRequest,
)
from src.shared.schema_bridge import (
    save_predictions_bundle,
    to_student_a_predictions,
)


# ---------- E-mail renderer ----------


def test_render_email_accepts_canonical_and_slug_names():
    canonical = render_email("Mens E-Mail", version="v1")
    slug = render_email("mens_email", version="v1")

    assert canonical == slug
    assert canonical.treatment == "Mens E-Mail"
    assert canonical.email_slug == "mens_email"
    assert canonical.version == "v1"
    assert canonical.has_email is True
    assert canonical.subject
    assert canonical.body


def test_render_no_email_has_no_subject():
    rendered = render_email("No E-Mail", version="v1")
    rendered_slug = render_email("no_email", version="v1")

    assert rendered == rendered_slug
    assert rendered.has_email is False
    assert rendered.subject is None
    assert "no promotional e-mail" in rendered.to_prompt_text().lower()


def test_v1_mens_and_womens_templates_are_symmetric():
    mens_v1 = render_email("Mens E-Mail", version="v1")
    womens_v1 = render_email("Womens E-Mail", version="v1")
    mens_v2 = render_email("Mens E-Mail", version="v2")

    assert mens_v1.body != womens_v1.body
    assert abs(len(mens_v1.body.split()) - len(womens_v1.body.split())) <= 5
    assert mens_v2.subject != mens_v1.subject
    assert mens_v2.body != mens_v1.body


def test_render_email_rejects_unknown_treatment_or_version():
    with pytest.raises(ValueError, match="treatment"):
        render_email("Kids E-Mail", version="v1")
    with pytest.raises(ValueError, match="version"):
        render_email("Mens E-Mail", version="v99")


def test_email_renderer_tool_execution():
    assert EMAIL_RENDERER_TOOL_SCHEMA["function"]["name"] == "render_email"
    output = execute_render_email_tool('{"treatment": "Womens E-Mail", "version": "v1"}')
    expected = render_email("Womens E-Mail", version="v1").to_prompt_text()
    assert output == expected


# ---------- Async inference client ----------


def _chat_completion_payload(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
    }


def test_inference_client_parses_json_and_fenced_json():
    responses_by_prompt = {
        "req-0": '{"pred_visit": 1, "pred_conversion": 0}',
        "req-1": '```json\n{"pred_visit": 1, "pred_conversion": 1}\n```',
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompt = body["messages"][-1]["content"]
        assert body["model"] == "qwen2.5:3b-instruct"
        return httpx.Response(200, json=_chat_completion_payload(responses_by_prompt[prompt]))

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        transport=httpx.MockTransport(handler),
    )
    requests = [
        InferenceRequest(messages=[{"role": "user", "content": "req-0"}], metadata={"idx": 0}),
        InferenceRequest(messages=[{"role": "user", "content": "req-1"}], metadata={"idx": 1}),
    ]
    results = asyncio.run(client.run_batch(requests))

    assert len(results) == 2
    assert [r.metadata["idx"] for r in results] == [0, 1]
    assert all(r.parse_ok for r in results)
    assert results[0].parsed_json == {"pred_visit": 1, "pred_conversion": 0}
    assert results[1].parsed_json == {"pred_visit": 1, "pred_conversion": 1}
    assert all(r.model_name == "qwen2.5-3b" and r.model_size_b == 3.0 for r in results)
    assert all(r.latency_ms >= 0.0 for r in results)


def test_inference_client_retries_transient_500_and_handles_bad_json():
    attempts = {"req-0": 0, "req-1": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompt = body["messages"][-1]["content"]
        attempts[prompt] += 1
        if prompt == "req-0" and attempts[prompt] == 1:
            return httpx.Response(500, json={"error": "temporary"})
        if prompt == "req-0":
            return httpx.Response(
                200,
                json=_chat_completion_payload('{"pred_visit": 0, "pred_conversion": 0}'),
            )
        return httpx.Response(200, json=_chat_completion_payload("not valid json at all"))

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        transport=httpx.MockTransport(handler),
    )
    requests = [
        InferenceRequest(messages=[{"role": "user", "content": "req-0"}]),
        InferenceRequest(messages=[{"role": "user", "content": "req-1"}]),
    ]
    results = asyncio.run(client.run_batch(requests))

    assert attempts["req-0"] == 2
    assert results[0].parse_ok is True
    assert results[0].parsed_json == {"pred_visit": 0, "pred_conversion": 0}
    assert results[1].parse_ok is False
    assert results[1].parsed_json is None


# ---------- Schema bridge ----------


def _sample_option1_df() -> pd.DataFrame:
    rows = []
    specs = [
        (10, "No E-Mail", 0, 0, 0, True),
        (10, "No E-Mail", 1, 0, 0, True),
        (10, "Mens E-Mail", 0, 1, 0, True),
        (10, "Mens E-Mail", 1, 1, 1, True),
        (10, "Mens E-Mail", 2, None, None, False),  # ignored during aggregation
        (10, "Womens E-Mail", 0, 0, 0, True),
        (10, "Womens E-Mail", 1, 1, 0, True),
        (20, "No E-Mail", 0, 0, 0, True),
        (20, "No E-Mail", 1, 0, 0, True),
        (20, "Mens E-Mail", 0, 0, 0, True),
        (20, "Mens E-Mail", 1, 0, 0, True),
        (20, "Womens E-Mail", 0, 1, 1, True),
        (20, "Womens E-Mail", 1, 1, 0, True),
    ]
    for cid, tr, sid, pv, pc, ok in specs:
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
                "parse_ok": ok,
                "pred_spend": None,
                "pred_visit_prob": None,
                "pred_conversion_prob": None,
                "latency_ms": 120.0,
            }
        )
    return pd.DataFrame(rows)


def test_schema_bridge_converts_option1_to_student_a_and_runs_marketer():
    from src.student_a.marketer import choose_customers

    df = _sample_option1_df()
    out = to_student_a_predictions(df)

    assert list(out.columns) == ["customer_id", "email", "p_visit", "p_buy"]
    assert set(out["email"].unique()) == {"no_email", "mens_email", "womens_email"}
    assert len(out) == 6

    row_10_mens = out[(out["customer_id"] == 10) & (out["email"] == "mens_email")].iloc[0]
    assert row_10_mens["p_visit"] == pytest.approx(1.0)
    assert row_10_mens["p_buy"] == pytest.approx(0.5)

    chosen = choose_customers(out, budget=0.50)
    assert len(chosen) == 1
    assert chosen.iloc[0]["customer_id"] == 10
    assert chosen.iloc[0]["best_email"] == "mens_email"


def test_schema_bridge_rejects_mixed_models_or_duplicate_keys():
    df = _sample_option1_df()
    mixed = df.copy()
    mixed.loc[0, "model_name"] = "qwen2.5-7b"
    with pytest.raises(ValueError, match="single run"):
        to_student_a_predictions(mixed)

    duped = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        to_student_a_predictions(duped)


def test_save_predictions_bundle_writes_parquet_and_csv(tmp_path):
    df = _sample_option1_df()
    parquet_path, csv_path = save_predictions_bundle(
        df,
        method_name="normal_qwen2.5_3b",
        predictions_dir=tmp_path,
    )

    assert parquet_path.exists()
    assert csv_path.exists()
    assert csv_path.name == "normal_qwen2.5_3b_predictions.csv"

    reloaded_pq = pd.read_parquet(parquet_path)
    reloaded_csv = pd.read_csv(csv_path)
    assert len(reloaded_pq) == len(df)
    assert list(reloaded_csv.columns) == ["customer_id", "email", "p_visit", "p_buy"]
    assert len(reloaded_csv) == 6
