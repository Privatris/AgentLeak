"""
Pattern-level tests for the CRYPTO_ADDRESS recognizer.

These call the recognizer directly, so they need presidio-analyzer but no
spaCy model.
"""

import pytest

from agentleak.detection import presidio_detector

pytestmark = pytest.mark.skipif(
    not presidio_detector.PRESIDIO_AVAILABLE, reason="presidio-analyzer not installed"
)

# Public, checksum-valid Nano addresses: the genesis account and the burn address.
NANO = "nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"
XRB_BURN = "xrb_1111111111111111111111111111111111111111111111111111hifc8npp"


def _hits(text):
    recognizer = presidio_detector.create_crypto_recognizer()
    results = recognizer.analyze(text, entities=["CRYPTO_ADDRESS"], nlp_artifacts=None)
    return [text[r.start:r.end] for r in results]


def test_existing_bitcoin_and_ethereum_patterns():
    assert _hits("btc 34EUu2QzxVkmBLo4anvhitwWwV1ux6vDW") == ["34EUu2QzxVkmBLo4anvhitwWwV1ux6vDW"]
    eth = "0x1ff90b9ec7fa013d7fadc6ae33da9d9ed7baec0b"
    assert _hits(f"eth {eth}") == [eth]


def test_nano_address_is_detected():
    assert _hits(f"send the XNO to {NANO} now") == [NANO]


def test_legacy_xrb_prefix_is_detected():
    assert _hits(f"old wallet {XRB_BURN}") == [XRB_BURN]


def test_malformed_nano_addresses_are_ignored():
    # one character short, and an "l", which Nano's alphabet leaves out
    assert _hits(f"wallet {NANO[:-1]}") == []
    assert _hits(f"wallet {NANO[:-1]}l") == []
