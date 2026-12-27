# DiT clean graph incident replay

The lab uses the deployed revision and does not contact a serving endpoint. The data directory is supplied at runtime. Run from the repository root.

## CPU transaction check

Set LOGDIR to the task's log folder containing trace.jsonl and deploy.yaml.

```bash
CUDA_VISIBLE_DEVICES='' python tools/clean_repro/replay_cpu.py "$LOGDIR/trace.jsonl"
```

This reproduces the body lengths of the 116 and 9 block sessions in the incident. The return to A extends the one observed block to 116 for comparison. The 9/8 shared row sizes were inferred from the prefix communication sizes and 432 reference rows. The first 26 graph entries are placeholder keys. The original traces lack exact victim keys, addresses and per-request hidden tensors.

The CPU test uses production assembly, key construction, LRU, graph binding update, page reservation/write/publish, eviction and close methods. It substitutes a synchronous write for a graph replay, two narrow test layers for the Transformer, and an explicit FIFO page allocator when vLLM is unavailable. The digest covers synthetic KV writes only. It cannot detect GPU pointer lifetime, collective failures, concurrent cancellation or perceptual quality changes.

## Isolated 8-rank check

Use the deployment's engine environment and an idle dedicated host. Run a separate torchrun process for each trial. Use a fresh output folder per invocation. No gateway, socket to a live service, ASR, Intent or VAE is needed. This is a worker-side isolation test.

```bash
export PYTHONPATH="$PWD/third_party/vllm-omni:${PYTHONPATH:-}"
torchrun --standalone --nproc-per-node=8 tools/clean_repro/replay_tp.py \
    --logs "$LOGDIR" --out "$RESULTS/limit32-cancel" --limit 32 --exact-shared --cancel
```

Compare the baseline against `--limit 64 --exact-shared --cancel`, then `--cancel` alone for the current template with shared buckets. To isolate clean, add --eager-clean while keeping 4-step denoise on graphs. Without --cancel the last B block commits normally. --cancel releases the active request after denoise, before clean, at a serialized worker boundary. It does not simulate a concurrent RPC interrupt. --audit adds binding checks and first/last layer KV comparisons with extra synchronizations. Use it only on a second diagnostic pass. A shorter LRU smoke test can use --exact-shared --limit 6 --fill-pairs 0.

The order is A, AA, B, ABA. AA controls for repeatability without switching. Compare per-rank JSON lines for noise, video and audio latents, and clean KV when audited. A divergent input is not evidence of stale state. The reference is from the provided task package. The default synthetic H50 cases exercise real DiT but cannot evaluate visual quality. For meaningful quality comparisons pass --conditions pointing to directories A and B of frozen condition_*.pt captures from isolated replay, eight A blocks and nine B blocks, with the same weights and protocol. The driver overrides session identity and uses the deployed legacy explicit seed derivation. Never reuse a single recording directory for both captures.
