# Duo Intent v2.1.3

Duo 1.2 uses the v2.1.2 Step16 adapter together with C2 Full Step384.
In `clock_off` mode the extra query and key projections and their gates
remain active. The extra dimensions do not receive time rotation. The
original position encoding, DeepStack inputs, and H50 extraction remain in use.

## Prepare the model

Follow the [Duo 1.2 setup guide](../third_party/vllm-omni/apps/duo/README.md#duo-12-bundles).
All three variants use the same causal base. Keep its tokenizer, adapter,
`intent_adapter/serving.protocol.json`, and `intent_adapter/adapters-384.pt`
together. The [v2.1.3 protocol](../configs/intent/v213/duo-1.2/serving.protocol.json)
records the hashes for the release bundle.

The preparation script selects the C2 file from the bundle and verifies
its SHA-256 digest. To supply the same file from another location, pass
`--intent-c2-clock-off /path/to/adapters-384.pt`. The expected digest is
`43dab7e6813c1c7f4cb676426d8c6d97909454e81d72337b6019c5f7280af30f`.

Use a fresh runtime directory and restart the engine when changing Intent
weights. KV caches cannot be shared across these configurations.
