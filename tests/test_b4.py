import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src.shared.schema_bridge import to_student_a_predictions, validate_option1_predictions
from src.student_b.customer_agent import CustomerAgent
from src.student_b.inference_client import AsyncInferenceClient
from src.student_b.orchestrator import run_campaign
from src.student_b.population_agent import PopulationAgent


def _chat_completion_payload(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
    }


def _mini_profiles_csv(tmp_path: Path, n: int = 4) -> Path:
    rows = [
        {"customer_id": 101, "recency": 2, "history": 240.50, "mens": 1, "womens": 0, "zip_code": "Suburban", "newbie": 0, "channel": "Web"},
        {"customer_id": 202, "recency": 8, "history": 85.00, "mens": 0, "womens": 1, "zip_code": "Urban", "newbie": 1, "channel": "Phone"},
        {"customer_id": 303, "recency": 4, "history": 520.00, "mens": 1, "womens": 1, "zip_code": "Rural", "newbie": 0, "channel": "Multichannel"},
        {"customer_id": 404, "recency": 11, "history": 45.99, "mens": 1, "womens": 0, "zip_code": "Urban", "newbie": 1, "channel": "Web"},
    ]
    path = tmp_path / "profiles.csv"
    pd.DataFrame(rows[:n]).to_csv(path, index=False)
    return path


def test_customer_agent_parses_continuous_probabilities_and_bridge_uses_them(tmp_path):
    from src.student_a.marketer import choose_customers

    profiles = pd.read_csv(_mini_profiles_csv(tmp_path, 2))
    call_idx = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            content = json.dumps({
                "reason": "Moderate interest",
                "visit_prob": 0.30,
                "buy_prob": 0.08,
                "pred_visit": 0,
                "pred_conversion": 0,
            })
        elif call_idx == 2:
            content = json.dumps({
                "reason": "Slight curiosity",
                "visit_prob": 0.10,
                "buy_prob": 0.02,
                "pred_visit": 0,
                "pred_conversion": 0,
            })
        elif call_idx == 3:
            # Row-wise fallback: buy_prob omitted, pred_conversion=1 used when exporting use_probs=True
            content = json.dumps({
                "reason": "Buying now",
                "visit_prob": 0.90,
                "pred_visit": 1,
                "pred_conversion": 1,
            })
        else:
            content = json.dumps({
                "reason": "Low match",
                "visit_prob": 0.05,
                "buy_prob": 0.01,
                "pred_visit": 0,
                "pred_conversion": 0,
            })
        return httpx.Response(200, json=_chat_completion_payload(content))

    client = AsyncInferenceClient(
        model_key="qwen2.5-3b",
        backend="local_ollama",
        max_concurrency=1,
        transport=httpx.MockTransport(handler),
    )
    personas = asyncio.run(PopulationAgent().generate_personas(profiles, client, prompt_mode="tabular"))
    df, reasons = asyncio.run(
        CustomerAgent().simulate_responses(
            profiles_df=profiles,
            personas=personas,
            client=client,
            experiment="prob_test",
            n_samples=2,
            reason_mode="all",
            include_probs=True,
            chunk_size=12,
        )
    )

    assert len(df) == 12
    validate_option1_predictions(df)
    assert len(reasons) == 12
    assert df["pred_visit_prob"].notna().all()
    assert df["pred_conversion_prob"].notna().sum() == 11
    assert df.loc[0, "pred_visit_prob"] == pytest.approx(0.30)
    assert df.loc[0, "pred_conversion_prob"] == pytest.approx(0.08)

    student_a_df = to_student_a_predictions(df, use_probs=True)
    assert list(student_a_df.columns) == ["customer_id", "email", "p_visit", "p_buy"]
    c101_no = student_a_df[(student_a_df["customer_id"] == 101) & (student_a_df["email"] == "no_email")].iloc[0]
    assert c101_no["p_visit"] == pytest.approx(0.20)
    assert c101_no["p_buy"] == pytest.approx(0.05)

    c101_mens = student_a_df[(student_a_df["customer_id"] == 101) & (student_a_df["email"] == "mens_email")].iloc[0]
    assert c101_mens["p_buy"] == pytest.approx(0.505)

    chosen = choose_customers(student_a_df, budget=0.50)
    assert len(chosen) == 1
    assert chosen.iloc[0]["customer_id"] == 101
    assert chosen.iloc[0]["best_email"] == "mens_email"


def test_orchestrator_resumes_from_checkpoint_without_repeating_calls(tmp_path):
    profiles_path = _mini_profiles_csv(tmp_path, 4)
    pred_dir = tmp_path / "predictions"
    trace_dir = tmp_path / "traces"
    ckpt_dir = tmp_path / "checkpoints"

    persona_calls_1 = 0
    customer_calls_1 = 0

    async def failing_handler(request: httpx.Request) -> httpx.Response:
        nonlocal persona_calls_1, customer_calls_1
        body = json.loads(request.content.decode())
        if '"persona"' in body["messages"][0]["content"]:
            persona_calls_1 += 1
            return httpx.Response(200, json=_chat_completion_payload('{"persona": "You are a shopper."}'))
        customer_calls_1 += 1
        if customer_calls_1 <= 12:
            return httpx.Response(
                200,
                json=_chat_completion_payload(
                    '{"reason": "Maybe", "visit_prob": 0.2, "buy_prob": 0.05, "pred_visit": 0, "pred_conversion": 0}'
                ),
            )
        return httpx.Response(503, json={"error": "simulated crash"})

    res1 = asyncio.run(
        run_campaign(
            models=["qwen2.5-3b"],
            backend="local_ollama",
            n_customers=4,
            n_samples=2,
            seed=42,
            experiment="ckpt_test",
            profiles_path=profiles_path,
            predictions_dir=pred_dir,
            traces_dir=trace_dir,
            checkpoint_dir=ckpt_dir,
            chunk_size=12,
            resume=True,
            transport=httpx.MockTransport(failing_handler),
        )
    )
    assert persona_calls_1 == 4
    assert res1[0]["checkpoint_path"].exists()
    ckpt_lines = res1[0]["checkpoint_path"].read_text(encoding="utf-8").strip().splitlines()
    assert len(ckpt_lines) == 12

    persona_calls_2 = 0
    customer_calls_2 = 0

    async def healthy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal persona_calls_2, customer_calls_2
        body = json.loads(request.content.decode())
        if '"persona"' in body["messages"][0]["content"]:
            persona_calls_2 += 1
            return httpx.Response(200, json=_chat_completion_payload('{"persona": "You are a shopper."}'))
        customer_calls_2 += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                '{"reason": "Recovered", "visit_prob": 0.4, "buy_prob": 0.1, "pred_visit": 1, "pred_conversion": 0}'
            ),
        )

    res2 = asyncio.run(
        run_campaign(
            models=["qwen2.5-3b"],
            backend="local_ollama",
            n_customers=4,
            n_samples=2,
            seed=42,
            experiment="ckpt_test",
            profiles_path=profiles_path,
            predictions_dir=pred_dir,
            traces_dir=trace_dir,
            checkpoint_dir=ckpt_dir,
            chunk_size=12,
            resume=True,
            transport=httpx.MockTransport(healthy_handler),
        )
    )
    assert persona_calls_2 == 0
    assert customer_calls_2 == 12
    df_final = pd.read_parquet(res2[0]["parquet_path"])
    assert len(df_final) == 24
    assert bool(df_final["parse_ok"].all()) is True


def test_orchestrator_runs_both_models_on_same_customers_and_caps_inspector(tmp_path):
    profiles_path = _mini_profiles_csv(tmp_path, 4)
    pred_dir = tmp_path / "predictions"
    trace_dir = tmp_path / "traces"
    ckpt_dir = tmp_path / "checkpoints"

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if '"persona"' in body["messages"][0]["content"]:
            return httpx.Response(200, json=_chat_completion_payload('{"persona": "You are a shopper."}'))
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                '{"reason": "Checks store", "visit_prob": 0.25, "buy_prob": 0.04, "pred_visit": 0, "pred_conversion": 0}'
            ),
        )

    results = asyncio.run(
        run_campaign(
            models=["qwen2.5-3b", "qwen2.5-7b"],
            backend="local_ollama",
            n_customers=4,
            n_samples=2,
            seed=42,
            experiment="dual_test",
            inspector_limit=2,
            profiles_path=profiles_path,
            predictions_dir=pred_dir,
            traces_dir=trace_dir,
            checkpoint_dir=ckpt_dir,
            chunk_size=12,
            transport=httpx.MockTransport(handler),
        )
    )

    assert len(results) == 2
    ids_3b = set(pd.read_parquet(results[0]["parquet_path"])["customer_id"].unique())
    ids_7b = set(pd.read_parquet(results[1]["parquet_path"])["customer_id"].unique())
    assert ids_3b == ids_7b == {101, 202, 303, 404}

    for r in results:
        assert r["parquet_path"].exists()
        assert r["csv_path"].exists()
        assert r["inspector_html_path"].exists()
        html = r["inspector_html_path"].read_text(encoding="utf-8")
        marker = '<script id="trace-data" type="application/json">'
        start = html.index(marker) + len(marker)
        end = html.index("</script>", start)
        payload = json.loads(html[start:end])
        assert payload["meta"]["n_customers"] == 4
        assert payload["meta"]["traced_customers"] == 2
        assert len(payload["customers"]) == 2


def test_colab_notebook_is_valid_nbformat_and_sequences_vllm():
    nb_path = Path("notebooks/run_b4_b6_colab.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "src.student_b.orchestrator" in code_text
    assert "--backend" in code_text
    assert "colab_vllm" in code_text
    assert "Qwen/Qwen2.5-3B-Instruct" in code_text
    assert "Qwen/Qwen2.5-7B-Instruct" in code_text
    assert "terminate" in code_text
