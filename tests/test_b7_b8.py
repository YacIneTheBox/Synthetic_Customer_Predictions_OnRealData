import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src.student_b.b7_robustness import (
    format_scrambled_profile,
    render_scrambled_email,
    run_b7_robustness,
)
from src.student_b.xai_flip_analysis import (
    ATTRIBUTES,
    aggregate_uplift_top_features,
    perturb_profile,
    run_b8_xai,
)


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


def _mini_normal_parquet(pred_dir: Path, profiles_df: pd.DataFrame, model_name: str = "qwen2.5-3b") -> Path:
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in profiles_df.to_dict(orient="records"):
        cid = int(rec["customer_id"])
        for tr, bp in [("No E-Mail", 0.05), ("Mens E-Mail", 0.15 if rec["mens"] else 0.04), ("Womens E-Mail", 0.18 if rec["womens"] else 0.03)]:
            rows.append(
                {
                    "customer_id": cid,
                    "model_name": model_name,
                    "model_size_b": 3.0 if "3b" in model_name else 7.0,
                    "experiment": "normal",
                    "prompt_version": "v1",
                    "prompt_mode": "persona",
                    "treatment": tr,
                    "sample_id": 0,
                    "pred_visit": int(bp >= 0.10),
                    "pred_conversion": 0,
                    "parse_ok": True,
                    "pred_spend": None,
                    "pred_visit_prob": min(1.0, bp * 2.0),
                    "pred_conversion_prob": bp,
                    "latency_ms": 100.0,
                }
            )
    path = pred_dir / f"normal__{model_name}__persona.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_scramble_profile_and_emails_strips_hillstrom_and_gender_triggers():
    rec = {
        "customer_id": 101,
        "recency": 3,
        "history": 199.99,
        "mens": 1,
        "womens": 1,
        "zip_code": "Suburban",
        "newbie": 1,
        "channel": "Multichannel",
    }
    scrambled_text = format_scrambled_profile(rec)
    em_no = render_scrambled_email("No E-Mail")
    em_m = render_scrambled_email("Mens E-Mail")
    em_w = render_scrambled_email("Womens E-Mail")

    forbidden = (
        "hillstrom",
        "recency",
        "history",
        "mens",
        "womens",
        "men's",
        "women's",
        "suburban",
        "urban",
        "rural",
        "multichannel",
        "newbie",
        "phone",
        "web",
    )
    corpus = " ".join([scrambled_text, em_no.to_prompt_text(), em_m.to_prompt_text(), em_w.to_prompt_text()]).lower()
    for word in forbidden:
        assert word not in corpus, f"Found unscrambled trigger word {word!r} in: {corpus}"

    assert em_m.treatment == "Mens E-Mail"
    assert em_w.treatment == "Womens E-Mail"
    assert em_no.treatment == "No E-Mail"
    assert em_no.has_email is False
    assert "Line Alpha" in em_m.to_prompt_text()
    assert "Line Beta" in em_w.to_prompt_text()
    assert abs(len(em_m.body.split()) - len(em_w.body.split())) <= 3


def test_b7_robustness_runner_produces_paired_comparison_and_student_a_files(tmp_path):
    profiles_path = _mini_profiles_csv(tmp_path, 4)
    profiles_df = pd.read_csv(profiles_path)
    pred_dir = tmp_path / "predictions"
    audit_dir = tmp_path / "audit"
    traces_dir = tmp_path / "traces"
    _mini_normal_parquet(pred_dir, profiles_df, "qwen2.5-3b")

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if '"persona"' in body["messages"][0]["content"]:
            return httpx.Response(200, json=_chat_completion_payload('{"persona": "You are a v2 shopper."}'))
        user_msg = body["messages"][-1]["content"]
        if "Line Alpha" in user_msg:
            bp, vp, pv = 0.22, 0.45, 1
        elif "Line Beta" in user_msg:
            bp, vp, pv = 0.20, 0.40, 1
        elif "20% Off" in user_msg:
            bp, vp, pv = 0.30, 0.55, 1
        else:
            bp, vp, pv = 0.06, 0.12, 0
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                json.dumps({"reason": "Test", "visit_prob": vp, "buy_prob": bp, "pred_visit": pv, "pred_conversion": 0})
            ),
        )

    result = asyncio.run(
        run_b7_robustness(
            models=["qwen2.5-3b"],
            backend="local_ollama",
            n_customers=4,
            n_samples=1,
            seed=42,
            profiles_path=profiles_path,
            predictions_dir=pred_dir,
            audit_dir=audit_dir,
            traces_dir=traces_dir,
            transport=httpx.MockTransport(handler),
        )
    )

    assert (pred_dir / "scrambled__qwen2.5-3b__tabular.parquet").exists()
    assert (pred_dir / "scrambled_qwen2.5-3b_predictions.csv").exists()
    assert (pred_dir / "prompt_v2__qwen2.5-3b__persona.parquet").exists()
    assert (pred_dir / "prompt_v2_qwen2.5-3b_predictions.csv").exists()

    comp_path = result["comparison_csv_path"]
    assert comp_path.exists()
    comp_df = pd.read_csv(comp_path)
    assert len(comp_df) == 2
    for col in ["delta_mean_buy_prob", "uplift_spearman_r", "best_email_flip_rate"]:
        assert col in comp_df.columns
    assert result["report_md_path"].exists()


def test_perturb_single_attribute_modifies_only_target_field():
    rec = {
        "customer_id": 101,
        "recency": 2,
        "history": 150.0,
        "mens": 1,
        "womens": 0,
        "zip_code": "Suburban",
        "newbie": 1,
        "channel": "Phone",
    }
    for attr in ATTRIBUTES:
        pert = perturb_profile(rec, attr)
        if attr == "category":
            assert (pert["mens"], pert["womens"]) != (rec["mens"], rec["womens"])
            for k in rec:
                if k not in ("mens", "womens"):
                    assert pert[k] == rec[k]
        else:
            assert pert[attr] != rec[attr]
            for k in rec:
                if k != attr:
                    assert pert[k] == rec[k]

    leaked = dict(rec, visit=1)
    with pytest.raises(ValueError, match="leakage|forbidden"):
        perturb_profile(leaked, "recency")


def test_b8_xai_runner_computes_flip_rates_and_aligns_with_uplift_features(tmp_path):
    profiles_path = _mini_profiles_csv(tmp_path, 3)
    xai_dir = tmp_path / "xai"
    traces_dir = tmp_path / "traces"
    top_feat_csv = Path("outputs/xai/uplift_model_top_features.csv")

    agg_imp = aggregate_uplift_top_features(top_feat_csv)
    assert sum(agg_imp.values()) == pytest.approx(100.0, abs=0.5)
    assert agg_imp["category"] == pytest.approx(33.2, abs=0.1)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        msg = body["messages"][-1]["content"]
        # React strongly to category and history so flip rates and importance are non-degenerate.
        if "women's merchandise only" in msg and "Women's Collection" in msg:
            vp, bp, pv, pc = 0.70, 0.30, 1, 1
        elif "men's merchandise only" in msg and "Men's Collection" in msg:
            vp, bp, pv, pc = 0.65, 0.25, 1, 0
        elif "$650.00" in msg:
            vp, bp, pv, pc = 0.45, 0.15, 1, 0
        else:
            vp, bp, pv, pc = 0.10, 0.03, 0, 0
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                json.dumps({"reason": "Test XAI", "visit_prob": vp, "buy_prob": bp, "pred_visit": pv, "pred_conversion": pc})
            ),
        )

    result = asyncio.run(
        run_b8_xai(
            models=["qwen2.5-3b"],
            backend="local_ollama",
            n_customers=3,
            seed=42,
            profiles_path=profiles_path,
            uplift_features_path=top_feat_csv,
            xai_dir=xai_dir,
            traces_dir=traces_dir,
            transport=httpx.MockTransport(handler),
        )
    )

    flip_df = pd.read_csv(result["flip_rates_csv_path"])
    assert len(flip_df) == 6
    assert flip_df["xai_importance_pct"].sum() == pytest.approx(100.0, abs=0.5)
    assert flip_df["uplift_model_importance_pct"].sum() == pytest.approx(100.0, abs=0.5)
    assert result["summary_csv_path"].exists()
    assert result["report_md_path"].exists()
    html = result["dashboard_html_path"].read_text(encoding="utf-8")
    assert "<script src=" not in html.lower()
    assert "category" in html
