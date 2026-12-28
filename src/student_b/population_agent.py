"""Population agent: converts outcome-free customer profiles into cached personas."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.student_b.inference_client import AsyncInferenceClient, InferenceRequest
from src.student_b.profile_sampler import assert_no_outcome_leakage, purchase_group


@dataclass(frozen=True)
class PersonaRecord:
    customer_id: int
    model_name: str
    prompt_version: str
    prompt_mode: str
    persona_text: str
    parse_ok: bool
    latency_ms: float


def format_tabular_profile(profile: Mapping[str, Any]) -> str:
    assert_no_outcome_leakage(profile)
    group = purchase_group(profile)
    category_phrase = {
        "Men's only": "men's merchandise only",
        "Women's only": "women's merchandise only",
        "Both": "both men's and women's merchandise",
    }[group]
    newbie_label = "new customer (acquired in the last 12 months)" if int(profile["newbie"]) == 1 else "returning customer (already active prior to the last 12 months)"
    return (
        f"You are a {newbie_label} living in a {profile['zip_code']} area who shops via {profile['channel']}. "
        f"Over the past 12 months you spent ${float(profile['history']):.2f} buying {category_phrase}, "
        f"with your most recent purchase {int(profile['recency'])} month(s) ago."
    )


def build_population_messages(
    profile: Mapping[str, Any],
    prompt_version: str = "v1",
) -> list[dict[str, str]]:
    assert_no_outcome_leakage(profile)
    facts = format_tabular_profile(profile)
    if prompt_version == "v2":
        style_hint = "Write a crisp, matter-of-fact shopping profile focusing on habits and recency."
    else:
        style_hint = "Write 2 to 3 natural, concise sentences in the second person starting with 'You are'."
    return [
        {
            "role": "system",
            "content": (
                "You create faithful synthetic retail customer personas for marketing research. "
                'Respond ONLY with valid JSON: {"persona": "..."}. '
                "Use ONLY the provided 12-month shopping facts. Do NOT invent age, gender identity, "
                "occupation, income level, family status, or future visit/purchase outcomes."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{style_hint}\n\n"
                f"Verified customer shopping facts:\n"
                f"- customer_id: {int(profile['customer_id'])}\n"
                f"- recency_months: {int(profile['recency'])}\n"
                f"- history_spend_usd: ${float(profile['history']):.2f}\n"
                f"- bought_mens: {int(profile['mens'])}\n"
                f"- bought_womens: {int(profile['womens'])}\n"
                f"- zip_code: {profile['zip_code']}\n"
                f"- newbie: {int(profile['newbie'])}\n"
                f"- channel: {profile['channel']}\n\n"
                f"Summary: {facts}"
            ),
        },
    ]


def _load_persona_cache(
    cache_path: Path,
    model_name: str,
    prompt_version: str,
    prompt_mode: str,
) -> dict[int, PersonaRecord]:
    cached: dict[int, PersonaRecord] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if (
                item.get("model_name") == model_name
                and item.get("prompt_version") == prompt_version
                and item.get("prompt_mode") == prompt_mode
                and item.get("parse_ok") is True
            ):
                rec = PersonaRecord(
                    customer_id=int(item["customer_id"]),
                    model_name=str(item["model_name"]),
                    prompt_version=str(item["prompt_version"]),
                    prompt_mode=str(item["prompt_mode"]),
                    persona_text=str(item["persona_text"]),
                    parse_ok=bool(item["parse_ok"]),
                    latency_ms=float(item["latency_ms"]),
                )
                cached[rec.customer_id] = rec
    return cached


def _append_persona_cache(cache_path: Path, records: list[PersonaRecord]) -> None:
    if not records:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


class PopulationAgent:
    async def generate_personas(
        self,
        profiles_df: pd.DataFrame,
        client: AsyncInferenceClient,
        prompt_version: str = "v1",
        prompt_mode: str = "persona",
        cache_path: Path | None = None,
        chunk_size: int = 25,
        on_progress: Callable[[int, int, int], None] | None = None,
    ) -> dict[int, PersonaRecord]:
        assert_no_outcome_leakage(profiles_df)
        if prompt_mode not in {"persona", "tabular"}:
            raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}. Expected 'persona' or 'tabular'.")

        records_list = profiles_df.to_dict(orient="records")
        total = len(records_list)
        result: dict[int, PersonaRecord] = {}

        if prompt_mode == "tabular":
            for rec in records_list:
                cid = int(rec["customer_id"])
                result[cid] = PersonaRecord(
                    customer_id=cid,
                    model_name=client.model_name,
                    prompt_version=prompt_version,
                    prompt_mode="tabular",
                    persona_text=format_tabular_profile(rec),
                    parse_ok=True,
                    latency_ms=0.0,
                )
            if on_progress:
                on_progress(total, total, 0)
            return result

        cached = (
            _load_persona_cache(cache_path, client.model_name, prompt_version, prompt_mode)
            if cache_path is not None
            else {}
        )
        pending: list[dict[str, Any]] = []
        for rec in records_list:
            cid = int(rec["customer_id"])
            if cid in cached:
                result[cid] = cached[cid]
            else:
                pending.append(rec)

        cached_count = len(result)
        if on_progress and cached_count:
            on_progress(cached_count, total, cached_count)

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            requests = [
                InferenceRequest(
                    messages=build_population_messages(rec, prompt_version=prompt_version),
                    metadata={"customer_id": int(rec["customer_id"]), "rec": rec},
                    temperature=0.3,
                    max_tokens=160,
                    json_mode=True,
                )
                for rec in chunk
            ]
            responses = await client.run_batch(requests)
            new_records: list[PersonaRecord] = []
            for resp in responses:
                cid = int(resp.metadata["customer_id"])
                rec = resp.metadata["rec"]
                raw_persona = (
                    resp.parsed_json.get("persona")
                    if resp.parse_ok and isinstance(resp.parsed_json, dict)
                    else None
                )
                if isinstance(raw_persona, str) and raw_persona.strip():
                    persona_rec = PersonaRecord(
                        customer_id=cid,
                        model_name=resp.model_name,
                        prompt_version=prompt_version,
                        prompt_mode=prompt_mode,
                        persona_text=raw_persona.strip(),
                        parse_ok=True,
                        latency_ms=resp.latency_ms,
                    )
                else:
                    persona_rec = PersonaRecord(
                        customer_id=cid,
                        model_name=resp.model_name,
                        prompt_version=prompt_version,
                        prompt_mode=prompt_mode,
                        persona_text=format_tabular_profile(rec),
                        parse_ok=False,
                        latency_ms=resp.latency_ms,
                    )
                result[cid] = persona_rec
                new_records.append(persona_rec)

            if cache_path is not None:
                _append_persona_cache(cache_path, new_records)
            if on_progress:
                on_progress(len(result), total, cached_count)

        return result
