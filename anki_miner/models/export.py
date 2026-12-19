"""Options that travel with a prepared file export and its retries."""

from dataclasses import dataclass
from typing import Literal

JsonExportScope = Literal["full_provenance", "selected_fields"]
MediaExportPolicy = Literal["require_all", "available"]


@dataclass(frozen=True, slots=True)
class RichExportPolicy:
    json_scope: JsonExportScope = "full_provenance"
    media_policy: MediaExportPolicy = "require_all"
    audio_track_override: int | None = None


DEFAULT_EXPORT_POLICY = RichExportPolicy()
