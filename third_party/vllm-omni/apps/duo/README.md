# Duo Online Serving Example

This example prepares a local runtime for a duplex audio/video service with
live camera and microphone input, uploaded video, side-by-side input/output
playback, and cancellation. It uses native vLLM Intent, Realization, ASR, and
an audio/video Codec. The interface retains a complete default system
prompt, supports editing it, and accepts a new reference image. The page
selects 576×768 portrait or 768×576 landscape before a session; reference
images and input video are resized with letterboxing rather than cropped.
Presets and both orientations are warmed on startup. For the
architecture, scheduling, protocol, and limitations see
[Duo serving with vLLM-Omni](../../docs/serving/duo.md).

## Prerequisites

The example deployment template targets eight GPUs with ASR, Intent TP4,
Realization TP8, and four Codec tile lanes. It assumes a compatible Linux, CUDA, PyTorch,
vLLM-Omni and FlashAttention environment. Follow the repository installation
instructions for the engine and install the example web requirements into a
separate Python environment. `requirements-engine.txt` is a reference package
list, not a complete portable environment specification; dependency and GPU
compatibility must be verified on the target. The web environment needs the
packages in `requirements-web.txt`. The preparation command requires PyYAML
and Pillow in the Python environment used to run it.

When building from a source archive without `.git` metadata, set
`VLLM_OMNI_VERSION_OVERRIDE=0.0.0.dev0` in the build environment so the
version can be determined. A compatible build environment, including the
repository's build dependencies, is still required.

For [Duo 1.2 bundles](#duo-12-bundles), use the shared causal base and
the desired Realization variant. The base includes Intent, ASR and Codec.
Supply a matching reference image and latent. Only load trusted checkpoints
because the launcher uses `--trust-remote-code`.

For the older layout, supply these artifacts separately:

- A Duo causal-base checkpoint directory containing `Ref2VA`,
  `FL2VA/text_encoder`, `FL2VA/video_vae`, and `FL2VA/audio_vae`. The
  launch uses `--trust-remote-code`, so the checkpoint code must be trusted.
- The matching Realization 4NFE adapter and Intent adapter directory with its tokenizer,
  plus the corresponding Intent protocol manifest JSON. These are not included
  in this repository; a base checkpoint alone is insufficient.
- A compatible ASR model and a reference image with its matching reference
  latent, encoded for the selected geometry (FP32 posterior mean and channel
  normalization). Use reference material you have permission to process.
- For FP8 attention, a calibration profile for the selected checkpoint and TP layout.
  See [component tools](../../benchmarks/diffusion/duo/README.md).

Intent uses the per-block pixel budget from
`training_options.video_cache_contract.max_pixels` in the protocol manifest.
The field accepts an integer or a single-element array. A missing or ambiguous
budget in a declared contract stops session setup. Older manifests without
a video cache contract retain the historical 16,384 budget. Check the first
block's `Duo Intent video` log for the resolved budget, grid and visual token
count. For example, 17 frames at 320 × 384 with a 262,144 budget produce a
9 × 8 × 6 grid and 108 visual tokens.

Model and adapter access and weight licenses are determined by their providers.
Model adapters, protocol metadata, and FP8 profiles are supplied with the
corresponding model release.

## Included Demo Personas

`apps/duo/assets/personas` includes the 海边女孩 and 卫衣男孩 descriptions,
576 x 768 reference images and matching reference tensors. Use
`--personas-dir /path/to/apps/duo/assets/personas` together with the selected
preset's `portrait.jpg` and `reference.pt` as `--reference-image` and
`--reference-latent`. See the [preset notes](assets/personas/README.md).
Custom images and changed codecs still require reference encoding.

## Microphone Noise Gate

Studio starts in raw microphone mode with the noise gate enabled at
-40 dBFS. Classic also defaults to -40 dBFS in raw mode.
When enabled, two consecutive 20 ms windows (10 ms hop) above the threshold
keep the whole block. Speech near the end of a block lowers the threshold by
6 dB for the first 120 ms of the next block. Other blocks are zeroed.
With the gate off, recordings keep the original samples. ASR skips blocks
whose windows all fall below -70 dBFS. Video and turn timing continue.
Uploaded videos and samples are unchanged.

### Optional CAM++ speaker gate

The web gateway can check each 17/24 s microphone block on CPU before Duo's
streaming ASR. Accepted blocks retain their original audio. Rejected blocks
keep their video and commit, with no audio sent to ASR or the call recording.
Voices overlapping within an accepted block can still be heard. This feature
does not authenticate users.

Install the optional dependencies in the **web** environment. Use matching
CPU builds of torch and torchaudio. Save both models outside the checkout
and export their paths in the shell that starts the prepared runtime.

```bash
/path/to/web/bin/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
/path/to/web/bin/python -m pip install onnxruntime
mkdir -p "$HOME/duo-speaker-models"
export DUO_CAM_MODEL="$HOME/duo-speaker-models/campplus.onnx"
export DUO_VAD_MODEL="$HOME/duo-speaker-models/silero_vad.onnx"
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx -o "$DUO_CAM_MODEL"
curl -fL https://huggingface.co/istupakov/silero-vad-onnx/resolve/8b14476858ef240c50b3884bb38cc67290c1cc70/silero_vad.onnx -o "$DUO_VAD_MODEL"
sha256sum -c <<EOF
e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25  $DUO_CAM_MODEL
1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3  $DUO_VAD_MODEL
EOF
```

After both checks pass, start the gateway as described under Run. Use HTTPS
or localhost for microphone access. Choose a mode before each live call.

- **预注册** (Classic default when configured) records the current caller for five
  seconds before connecting to Duo. Speak alone for at least two seconds.
  Invalid audio requires a new attempt. The gateway consumes this first
  binary message in memory before starting the recorder. Each call needs
  a new recording. The reference and embedding are never saved.
- **免注册** uses Silero speech detection while learning from the call.
  Speak first for about five seconds. Only blocks passing both the energy
  and speech checks count toward the 14-block learning budget. Locking
  requires at least seven elapsed blocks and three 0.8 s voiced segments.
  With multiple clusters, wait until ten elapsed blocks and require a 60%
  majority including the last four segments. If the budget runs out before
  lock, continue with speech detection alone. Other speakers may pass
  before lock. Normal call recording applies from the start.
- **原始收音** uses the original adjustable browser threshold. This is the
  only path when the gateway starts without `DUO_CAM_MODEL`.

In Classic, both CAM++ modes bypass the browser threshold. In Studio,
the noise gate applies to all microphone modes. After enrollment the cosine
threshold is 0.29, with a 0.28 hold for up to three weak blocks. A drop over
0.30 after two scores of at least 0.60 closes the gate. The minimum RMS is
0.006. Run `PYTHONPATH=web python -m unittest discover -s tests` from
`apps/duo` to check the policy without model downloads or recordings.

## Prepare a Reference Latent

Place a portrait named `portrait.jpg` in an operator-owned directory, sized for
the configured geometry. With the trusted base checkpoint and engine environment
available, run the encoder on an allocated GPU:

```bash
DUO_MODEL_ROOT=/path/to/Duo-1.0-causal-base DUO_REFERENCE_DEVICE=cuda:0 \
  /path/to/engine/bin/python apps/duo/web/encode_portrait.py \
  /path/to/reference-folder
```

The encoder loads the checkpoint's video codec through `load_codec` with
trusted remote code, computes the posterior mean in FP32, and writes a
normalized BF16 `reference.pt` in that folder. Supply the same image and its
latent to the preparation command. The gateway uses the same encoder in
resident mode for subsequently uploaded reference images. Validate the encoder
with the chosen checkpoint and geometry on the target system.

## Prepare a Runtime

### Duo 1.2 bundles

Use the matching 1.2 causal base for shared components. The bundled
`intent_adapter/serving.protocol.json` selects the tokenizer and Step16
adapter. Preparation checks the C2 Step384 file against the protocol and
uses the bundled ASR model. Leave `--intent-protocol` unset for this layout.
The [release protocol](../../../../configs/intent/v213/duo-1.2/serving.protocol.json)
is included for verification. Keep the base in place while serving because
the runtime links to its weights. Run from `third_party/vllm-omni`.

```bash
/path/to/engine/bin/python apps/duo/prepare.py \
  --runtime-dir /path/to/new-runtime \
  --model-root /models/Duo-1.2-causal-base \
  --realization-dcp /models/Duo-1.2-distill \
  --reference-image apps/duo/assets/personas/portraits/seaside/portrait.jpg \
  --reference-latent apps/duo/assets/personas/portraits/seaside/reference.pt \
  --engine-python /path/to/engine/bin/python \
  --web-python /path/to/web/bin/python
```

For serialized FP8, replace the DCP argument with
`--fp8-transformer /models/Duo-1.2-distill-quant`. For causal sampling
use `--realization-dcp /models/Duo-1.2-causal-base` with the complete base.
The 1.2 backbone is FL2VA. Earlier Ref2VA releases use a different backbone
even when their tensor index and configuration hashes match.

### Explicit component paths

Run from `third_party/vllm-omni`, substituting local paths for every artifact and
both Python environments. `prepare.py` creates a new directory and writes
configuration and launch scripts; it does not launch the service.

```bash
/path/to/engine/bin/python apps/duo/prepare.py \
  --runtime-dir /path/to/new-runtime \
  --model-root /path/to/Duo-1.0-causal-base \
  --intent-adapter /path/to/intent-adapter \
  --intent-protocol /path/to/serving.protocol.json \
  --realization-adapter /path/to/realization-adapter.safetensors \
  --asr-model /path/to/asr-model \
  --reference-image /path/to/reference.png \
  --reference-latent /path/to/reference.mean.pt \
  --engine-python /path/to/engine/bin/python \
  --web-python /path/to/web/bin/python \
  --precision bf16
```

With a BF16 base and a separate adapter, BF16 is the default. To use online FP8
GEMM conversion and FP8 attention, add
`--precision fp8 --fp8-profiles '/path/to/profile.rank{rank}.pt'`.

For the Duo release DCP format, replace the `--realization-adapter` line with:

```bash
--realization-dcp /path/to/Duo-1.0-distill
```

The flag also accepts the package's `realization/` or `realization/dcp/`
directory. Preparation reads the LoRA on the CPU once and writes
`realization_adapter.safetensors` into the runtime directory. Reuse that runtime to
restart the service without exporting again. Run preparation with the engine
Python and allow space for the exported adapter (about 2.6 GiB per Duo v1
checkpoint).

Use `--realization-dcp` only with checkpoints from a trusted publisher. PyTorch
deserializes DCP metadata before the adapter tensor checks. For distribution
as a tensor-only adapter, use the exported `realization_adapter.safetensors` with
`--realization-adapter` and the matching model configuration.

Use the matching backbone at `<model-root>/Ref2VA/transformer` in the layout
described above. Provide the matching Intent adapter, serving manifest, ASR
and base Codec components as usual. For `Duo-1.0-distill`, get these shared
components from `Duo-1.0-causal-base`. Preparation selects 4 steps with flow
shift 5.0 for the distill DCP, or 50 steps with flow shift 1.0 for the Duo 1.0
and 1.2 causal-base DCPs.

For an already merged, serialized ModelOpt FP8 checkpoint, replace
`--realization-adapter` with `--fp8-transformer /path/to/checkpoint/transformer`.
Keep `--model-root` pointed at the original base root for the Intent and Codec
components. The loader uses serialized FP8 codes and scales directly.
Without `--fp8-profiles`, this path uses BF16 attention. To enable FP8
attention, supply a matching per-rank profile path with literal `{rank}`.
`--fa3-library /path/to/library.so` optionally selects the full-API FA3 build
when profiles are supplied; otherwise the runtime uses official vLLM FA3.
See the [component tools](../../benchmarks/diffusion/duo/README.md).

`--no-defer-clean` disables the default early delivery before clean. Joint
execution is a separate optional path: add `--no-defer-clean --joint-execution`
to select it. The default template does not enable joint execution.
`--decode-backend native` selects the native codec instead of SolarX.
`--reference-window-chunks` sets the Realization reference window, including the
current block (default 21); zero disables the window. See `--help` for all options.

Realization uses an anchored KV reset by default: the clean KV of the first
`--first-gen-ref-chunks` (10) generated blocks is never evicted, and every
`--kv-reset-chunks` (20) blocks the ordinary history is cut to the previous
block. A media reset drops only the ordinary history; the anchors stay. Set
both options to 0 to disable it; joint execution and `--clean-history-chunks`
require that.

`--clean-history-chunks 2` lets the Realization clean pass read the shared prefix,
the current block and at most two earlier AV blocks. Zero excludes all
earlier AV blocks. This does not shorten denoising history or reset the
codec. Omit the option to use the original clean history policy. A bounded
clean window requires separate clean execution.

Intent retains a 32,768-token KV window in the app deployment. Its absolute
multimodal RoPE positions continue advancing as old blocks leave that window.
The Duo templates reserve 1,048,576 positions for this coordinate range.
Before the next block would exceed the position table, the service ends the
call with a message to start a new call.

For Intent v2.1.2 and v2.1.3, new runtimes use the v2 video system prompt by default.
Select it with `--intent-system-prompt-version v2` or restore the previous
template with `--intent-system-prompt-version legacy`. The session key is
`intent_system_prompt_version`. The gateway previews the same template the
engine renders from the original description. An explicitly edited complete
message takes precedence. For either template, Realization shares the
Intent hidden states from the opening quote through the description.
The closing quote and following instructions are excluded. Tokenization
uses the entire chat prefix. A token containing the opening quote can
include a leading space. A token containing the closing quote can also
contain final punctuation, in which case the entire token is excluded.

The default spoken-token repetition penalty is 1.1. Set
`--intent-spoken-repetition-penalty 1.0` to disable it. This setting is
independent of the bigram penalty below. Regenerate the runtime and restart
the engine and gateway to pick up new defaults.

Studio selects `rb1_w10_tail64` by default. The engine default for clients
without a preset is `win4_auto_r0_nosystem`. It continues from up to three
adjacent audio chunks and their text, submitting each new transcript immediately.
A gap, two consecutive empty outputs or a change of language header breaks
continuation. No previous transcript is rewritten.

For optional language priors, pass `--asr-language-bias 0.6 0.35 0.45` to
`prepare.py` in win4 mode. These example logit offsets apply to Chinese,
English and the last confirmed language respectively. Offsets stack and
only affect the language token. Omit the flag to keep the original behavior.

With this option win4 commits the first transcript immediately. The next
contiguous chunk decodes both audio blocks together without a language or
text prefix from the first. Only the joint label can earn a future history
bonus, provided it occupies one token, has at least 70% raw probability and
the decode adds words. The last confirmed language survives a pause and
is cleared on session reset.

The joint transcript replaces the ASR window's internal prefix. Intent gets
only the suffix after aligning the first transcript to the new prefix,
ignoring punctuation and case and allowing at most one edit per three
characters (two edits maximum). If alignment fails, Intent receives the
full joint transcript and may retain an earlier error or overlap. No
committed text is rewritten. Decoding both blocks can add tokens to the
second request. Later blocks resume the normal sliding window.
`DUO_TRACE_PATH` records the selected language token ID and raw top-five
log probabilities, including the selected token if outside the top five.

Intent applies a default logit penalty of
2.0 to eligible bigrams from the last 24 speaking chunks still in its KV window.
Wait chunks do not consume a slot, and bigrams never cross a wait boundary.
Set `--intent-output-repeat-penalty 0` to disable the penalty.

When the current User chunk ends in `?` or `？` after trimming trailing whitespace,
native Intent adds 0.5 to the initial `<speak>` logit before greedy action selection.
Forced waits and subsequent body tokens are unchanged. Set
`--intent-question-speak-bias 0` in `prepare.py` or `"intent_question_speak_bias": 0`
in the session JSON to disable this adjustment.

Native Intent waits during initial silence. Each nonblank User transcript
releases this guard immediately and resets the reply counter. After Assistant
has generated a letter or digit in response, four consecutive model-generated
`<wait>` actions hold the next and all subsequent blank chunks at `<wait>`.
Forced waits never count towards this threshold. New User text still goes
through the configured opening and first-utterance rules. Video alone cannot
release the guard. Set `--intent-blank-wait-threshold N` in `prepare.py` or
`intent_blank_wait_threshold` in the session JSON. Zero disables the guard,
including its initial silence rule, while keeping the existing opening rules.

The demo keeps the final Chinese full stop in the chunk and Intent history.
Set `"strip_trailing_period": true` in the session JSON to remove a standalone
final Chinese full stop before committing the chunk to history.

An optional `--sample-dir` supplies operator-owned sample input. It must contain
`input_manifest.json` with `blocks` and `speech_blocks`, JPEG frames in
`camera_controlled/`, `input_mono16k.npy`, and `input_conversation.mp4`.
Without it, the demo sample is disabled and warmup uses a silent reference
frame; this does not exercise speech recognition. An optional `--personas-dir` can
supply a `personas.json` and matching `portraits/<key>/portrait.jpg` and
`reference.pt` files. Without it, preparation uses the supplied reference as
the default. For whole-recording ASR and alignment of uploaded video, provide
both `--alignment-python` and `--alignment-model`, plus
`--alignment-pythonpath` if required by that environment. Without the worker,
file input uses streaming-chunk ASR. Live ASR remains blockwise.

## Run

Start the backend first and the web gateway second on an allocated, otherwise
idle set of GPUs. The template uses logical devices 0–7; inspect and adjust
`deploy.yaml` for the allocated devices and memory before starting.

```bash
bash /path/to/new-runtime/serve.sh
```

If loading weights and compiling kernels exceeds the engine's startup timeouts,
pass longer timeouts in seconds to the same launcher:

```bash
bash /path/to/new-runtime/serve.sh --init-timeout 1500 --stage-init-timeout 900
```

In another terminal:

```bash
bash /path/to/new-runtime/run-web.sh
```

By default the backend and web gateway bind to localhost on ports 8091 and
18080. `--web-host`, `--web-port`, and `--backend-port` set the generated
configuration. Check backend `/health` and gateway `/status`, and wait for
warmup before using the page. A proxy must support WebSocket upgrades and the
intended upload sizes. Browser camera and microphone APIs require HTTPS or a
localhost secure context.

An uploaded-video job releases the session slot after 30 seconds without an
upload start or upload data, or after 10 minutes of total upload time.
The **Maximum reply tail**
setting bounds the generated video after the input, including in the aligned
ASR mode. In that mode the reply can end earlier when the assistant returns
to waiting, and the tail limit is rounded down to whole 17-frame chunks.

### Realization graph cache

The serial four-step template retains up to 64 graph slots per worker, allocated on demand.
The text refiner pads shared hidden rows to 16, 32, 64 or 128 independently of the reply
bucket. Longer descriptions retain their full length. Only real shared rows are included
in the persistent prefix. Omit `shared_graph_buckets` for exact shared shapes.

### Generation Seed

Under **Reference image and System prompt**, enter an integer from 0 to
4294967295 or choose **Random seed** to fill in a value. Leave it blank to use the configured seed (default 42).
The same seed and block index give the same noise seed across sessions. The setting applies when starting a live call or
submitting an uploaded-video job. Direct duplex clients can pass the same
integer as `extra_body.realization_seed` when starting a session.

The seed fixes the Realization noise sequence for the same chunk indices. It does not
control ASR or Intent, and identical seeds do not guarantee identical output
when the input, model, or runtime differs.

### Live AV delivery

With SolarX and deferred clean, `prepare.py` enables latent streaming by default.
Rebuild Studio and prepare a fresh runtime to use it. Select `--no-latent-stream`
to keep whole-block delivery. Classic, warmup, file jobs and clients that omit
`latent=1` on the gateway WebSocket still receive one packet per block.

Studio requests `latent=1`. The gateway forwards `duo_latent_stream: true` in the
session extra body. Each 17-frame block yields five ordered audio deltas with
1, 4, 4, 4 and 4 frames. They share `video.chunk_index` and carry zero-based
`latent_index`, `latent_count`, `chunk_complete` and half-open frame and sample
bounds inside `video`. The frame rate is 24 Hz. The 32 kHz PCM boundary at
frame F is `ceil(F * 32000 / 24)`. Acknowledge each transport event and play
each slice as it arrives. Only the last slice advances the input credit.
Unsegmented events are complete blocks.

Studio measures call latency once per chunk, from the logical end of input
capture to the first displayed frame. The first packet supplies the gateway
processing duration. The rest of the browser round trip includes network,
proxy and queueing time. Gateway commit timestamps persist until the final
slice, so each packet can be correlated with its input.

The three Codec measurements overlap. First-frame latency ends when the first
slice is decoded, before JPEG and PCM encoding. Current-frame time covers the
displayed latent's own decode and encoding. Whole-chunk time runs from the
first decode call through the final encoded packet, including scheduling gaps.
Gateway transcoding and packing are timed per slice. None of these measurements
requires a GPU synchronization.

The recording thread merges slices independently of playback. A saved call
interrupted mid-block retains its incomplete output as `uncommitted-output.json`
alongside the archive. Only complete output blocks enter the MP4 files.

### Recordings

Recordings are stored by default under the runtime's `recordings/` directory. Set
`--recordings-dir /path/to/recordings` when preparing the runtime to choose a
different archive directory. If launching the gateway directly, set
`DUO_RECORDINGS_DIR`; otherwise it defaults to `runtime/recordings`.

Completed live calls are saved under `calls/<id>/` as `input.mp4`, `output.mp4`,
and `comparison.mp4`. Uploaded-video jobs are saved under `file-jobs/<id>/`,
with the original upload retained as `input.media`. Manage access and retention
for the chosen archive directory and any uploaded or recorded media.
The demo shares these recordings with everyone who can reach the gateway.

The generated runtime contains configuration, caches, logs, and potentially
user media and results. Manage access and retention for that directory. Stop
only processes belonging to the instance, using the process manager or the
instance PID; avoid global process-kill commands.

## Verification

The default template uses 5-latent/17-frame blocks at 24 fps, four DMD steps,
new RoPE, flow shift 5, and same-block Codec output. It uses bounded Realization and
Intent history, a complete default system prompt, and listen-first behavior.
Custom reference images require the engine environment for encoding. The UI
accepts a system message, a short description, or structured persona fields.
Plain text is one description regardless of line count. Structured input
joins nonblank fields in order (`appearance`, `environment`, `voice`,
`initial_pose`) with a newline. Legacy preserves these line breaks. V2 turns
each line break into a space and labels the quoted text `Identity and appearance`.
Neither template filters future actions or appends default conversation rules.

`GET /presets` provides `prompt_input` for submission and `system_prompt` for
display. Send the original input in the existing `system_prompt` request field
unless the user edited the template. Keep the description label and enclosing
quotes when editing a complete template. A persona selected for a session
takes precedence over the engine's default message.

On the target deployment, verify live ASR and reply continuity, reference
encoding, video upload and comparison, cancellation, synchronization, and
long-context behavior.
