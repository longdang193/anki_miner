"""The test-side helper validates the actual full-release branch, not preview."""

import pytest

from tests._release_contract import stable_release_seed_commands, stable_release_smoke_languages

WORKFLOW = """
jobs:
  build:
    steps:
      - name: Stable seed
        if: needs.setup.outputs.preview != 'true'
        run: python scripts/fetch_language_pack_seeds.py "$RUNNER_TEMP/lang_pack_seeds" en de asr
      - name: Preview seed
        if: needs.setup.outputs.preview == 'true'
        run: python scripts/fetch_language_pack_seeds.py "$RUNNER_TEMP/lang_pack_seeds" de
      - name: Smoke
        env:
          BUNDLE_SMOKE_LANGS: ${{ needs.setup.outputs.preview == 'true' && 'de' || 'en de he' }}
"""


def test_preview_cannot_hide_missing_full_release_languages():
    assert stable_release_seed_commands(WORKFLOW)[0].endswith("en de asr")
    assert len(stable_release_seed_commands(WORKFLOW)) == 1
    assert stable_release_smoke_languages(WORKFLOW) == [["en", "de", "he"]]
    broken = WORKFLOW.replace("'en de he'", "'en he'")
    assert "de" not in stable_release_smoke_languages(broken)[0]


def test_upstream_plain_release_input_still_works():
    workflow = """
jobs:
  build:
    steps:
      - run: python scripts/fetch_language_pack_seeds.py "$RUNNER_TEMP/lang_pack_seeds" en de asr
      - env:
          BUNDLE_SMOKE_LANGS: en de he
"""
    assert stable_release_seed_commands(workflow)[0].endswith("en de asr")
    assert stable_release_smoke_languages(workflow) == [["en", "de", "he"]]


def test_unknown_dynamic_expression_needs_review():
    with pytest.raises(AssertionError, match="stable release language expression"):
        stable_release_smoke_languages(WORKFLOW.replace("'de' || 'en de he'", "inputs.language"))
