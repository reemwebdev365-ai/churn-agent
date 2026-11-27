"""Every offer and segment name must appear verbatim in data/policies/ (Yustina 1's docs)."""
from pathlib import Path
import pytest
from shared.rules import OFFERS, SEGMENTS

POLICIES = Path(__file__).resolve().parent.parent / "data" / "policies"
DOCS = [p for p in POLICIES.glob("*.md")] + [p for p in POLICIES.glob("*.txt")]


@pytest.mark.skipif(not DOCS, reason="no policy documents yet")
def test_all_names_appear_in_docs():
    text = "\n".join(p.read_text(encoding="utf8") for p in DOCS)
    missing = [n for n in list(OFFERS) + SEGMENTS if n not in text]
    assert not missing, f"missing from docs: {missing}"
