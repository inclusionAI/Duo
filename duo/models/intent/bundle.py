"""Keep the Realization training identity separate from the serving receipt."""

import hashlib
import json
from pathlib import Path


def read_protocol(adapter, path):
    """Return the protocol for inference and the file bound by complete.json."""
    adapter, path = Path(adapter), Path(path)
    training = adapter / "protocol_manifest.json"
    serving = adapter / "serving.protocol.json"
    selected = json.loads(path.read_text())
    if serving.is_file():
        receipt = json.loads(serving.read_text())
        if receipt.get("intent_version") == "2.1.3":
            original = json.loads(training.read_text())
            if selected not in (original, receipt):
                raise ValueError("Intent protocol differs from the Duo 1.2 bundle")
            if any(receipt.get(key) != value for key, value in original.items()):
                raise ValueError("Intent serving protocol differs from training metadata")
            if receipt.get("intent_c2_clock_off") != "adapters-384.pt":
                raise ValueError("Duo 1.2 requires Intent C2")
            clock = adapter / "adapters-384.pt"
            if not clock.is_file() or hashlib.sha256(clock.read_bytes()).hexdigest() != receipt.get(
                "intent_c2_sha256"
            ):
                raise ValueError("Missing or mismatched Intent C2 weights")
            return receipt, training
    if selected.get("intent_version") == "2.1.3" or (adapter / "adapters-384.pt").exists():
        raise ValueError("Duo 1.2 requires the bundled v2.1.3 serving.protocol.json")
    return selected, path


def video_budget(protocol, fallback=16384):
    options = (protocol or {}).get("training_options", {})
    if "video_cache_contract" not in options:
        return fallback
    contract = options["video_cache_contract"]
    value = contract.get("max_pixels") if isinstance(contract, dict) else None
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if type(value) is not int or value < 56 * 56:
        raise ValueError("Expected one valid Intent video pixel budget")
    return value
