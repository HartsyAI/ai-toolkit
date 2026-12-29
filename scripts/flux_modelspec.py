"""Flux conversion creates new artifacts. Do not copy a template's identity or digest."""
from datetime import date
from enum import Enum
from typing import Dict


class HeaderKey(str, Enum):
    """Subset verified against HartsyAI/ModelSpec registry/v1.json by the conversion test."""
    Date = "modelspec.date"
    Title = "modelspec.title"
    Author = "modelspec.author"
    License = "modelspec.license"
    Implementation = "modelspec.implementation"
    Architecture = "modelspec.architecture"
    Description = "modelspec.description"


def flux_header(*, transformer_only: bool) -> Dict[str, str]:
    fields = {HeaderKey.Date: date.today().isoformat()}
    if not transformer_only:
        fields.update({
            HeaderKey.Title: "Flex.1-alpha",
            HeaderKey.Author: "Ostris, LLC",
            HeaderKey.License: "Apache-2.0",
            HeaderKey.Implementation: "https://github.com/black-forest-labs/flux",
            HeaderKey.Architecture: "Flex.1-alpha",
            HeaderKey.Description: "Flex.1-alpha",
        })
    return {"format": "pt", **{key.value: value for key, value in fields.items()}}
