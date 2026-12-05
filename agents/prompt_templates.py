"""Shared fixed role templates, loaded from the revision prompt snapshot source."""
import json
from pathlib import Path

ROLES = json.loads((Path(__file__).resolve().parents[1] / "prompts/roles.json").read_text(encoding="utf-8"))
