"""Safe customer profile sampler with runtime anti-leakage checks."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.shared.paths import TEST_PROFILES

FORBIDDEN_OUTCOME_COLS = frozenset({"visit", "conversion", "spend", "segment", "email"})

SAMPLE_PROFILES_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "sample_customer_profiles",
        "description": (
            "Sample real anonymised customer profiles from the test set without any "
            "treatment arm or campaign outcomes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": 1, "default": 100},
                "seed": {"type": "integer", "default": 42},
            },
            "required": [],
        },
    },
}


def assert_no_outcome_leakage(data: pd.DataFrame | Mapping[str, Any]) -> None:
    keys = data.columns if isinstance(data, pd.DataFrame) else data.keys()
    leaked = sorted({str(k) for k in keys if str(k).strip().lower() in FORBIDDEN_OUTCOME_COLS})
    if leaked:
        raise ValueError(
            f"Outcome leakage blocked: forbidden columns detected: {leaked}. "
            "Student B agents must only read outcome-free test profiles."
        )


def purchase_group(profile: Mapping[str, Any]) -> str:
    mens = int(profile["mens"])
    womens = int(profile["womens"])
    if mens == 1 and womens == 1:
        return "Both"
    if mens == 1:
        return "Men's only"
    return "Women's only"


def sample_customer_profiles(
    n: int = 100,
    seed: int = 42,
    profiles_path: Path = TEST_PROFILES,
) -> pd.DataFrame:
    df = pd.read_csv(profiles_path)
    assert_no_outcome_leakage(df)
    k = min(int(n), len(df))
    if k <= 0:
        raise ValueError(f"Sample size n must be >= 1, got {n}.")
    return df.sample(n=k, random_state=seed).reset_index(drop=True)


def execute_sample_profiles_tool(arguments: dict[str, Any] | str) -> str:
    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    df = sample_customer_profiles(
        n=int(parsed.get("n", 100)),
        seed=int(parsed.get("seed", 42)),
    )
    return json.dumps(df.to_dict(orient="records"))
