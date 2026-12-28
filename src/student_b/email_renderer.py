"""Deterministic e-mail rendering tool for Student B's multi-agent pipeline."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.shared.paths import CONFIGS_DIR

DEFAULT_TEMPLATES_PATH = CONFIGS_DIR / "email_templates.yaml"

TREATMENT_TO_SLUG = {
    "No E-Mail": "no_email",
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
}
SLUG_TO_TREATMENT = {slug: canonical for canonical, slug in TREATMENT_TO_SLUG.items()}

EMAIL_RENDERER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "render_email",
        "description": (
            "Return the fixed promotional e-mail (or no-email context) for an A/B test "
            "treatment arm and template version."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "treatment": {
                    "type": "string",
                    "enum": list(TREATMENT_TO_SLUG.keys()),
                    "description": "Treatment arm name (or slug: no_email, mens_email, womens_email).",
                },
                "version": {
                    "type": "string",
                    "default": "v1",
                    "description": "Template version defined in configs/email_templates.yaml.",
                },
            },
            "required": ["treatment"],
        },
    },
}


@dataclass(frozen=True)
class RenderedEmail:
    treatment: str
    email_slug: str
    version: str
    has_email: bool
    subject: str | None
    body: str

    def to_prompt_text(self) -> str:
        if not self.has_email:
            return self.body
        return f"Subject: {self.subject}\n\n{self.body}"


@lru_cache(maxsize=4)
def _load_templates(path_str: str) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _normalize_treatment(treatment: str) -> str:
    if treatment in TREATMENT_TO_SLUG:
        return treatment
    key = treatment.strip().lower()
    if key in SLUG_TO_TREATMENT:
        return SLUG_TO_TREATMENT[key]
    raise ValueError(
        f"Unknown treatment {treatment!r}. Expected one of {list(TREATMENT_TO_SLUG)} "
        f"or {list(SLUG_TO_TREATMENT)}."
    )


def render_email(
    treatment: str,
    version: str = "v1",
    templates_path: Path | None = None,
) -> RenderedEmail:
    canonical = _normalize_treatment(treatment)
    path = templates_path or DEFAULT_TEMPLATES_PATH
    versions = _load_templates(str(path.resolve()))["versions"]
    if version not in versions:
        raise ValueError(f"Unknown template version {version!r}. Available: {sorted(versions)}.")

    entry = versions[version][canonical]
    subject = entry["subject"]
    return RenderedEmail(
        treatment=canonical,
        email_slug=TREATMENT_TO_SLUG[canonical],
        version=version,
        has_email=subject is not None,
        subject=subject,
        body=entry["body"].strip(),
    )


def execute_render_email_tool(arguments: dict[str, Any] | str) -> str:
    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    return render_email(
        treatment=parsed["treatment"],
        version=parsed.get("version", "v1"),
    ).to_prompt_text()
