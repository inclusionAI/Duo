<div align="center">

  <img src="./assets/duo-logo.svg" width="38%" alt="Duo" />

# Duo: A Reciprocal World Model for Full-Duplex Interaction

[![Homepage](https://img.shields.io/badge/-Homepage-0A66C2?logo=googlechrome&logoColor=white&labelColor=555)](https://duo-v1.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.15131-B31B1B?logo=arxiv&logoColor=white&labelColor=555)](https://arxiv.org/abs/2611.15131)
[![Hugging Face](https://img.shields.io/badge/-Hugging%20Face-FFD21E?logo=huggingface&logoColor=white&labelColor=555)](https://huggingface.co/collections/inclusionAI/duo-v1)
[![ModelScope](https://img.shields.io/badge/-ModelScope-624AFF?logo=modelscope&logoColor=white&labelColor=555)](https://www.modelscope.cn/collections/inclusionAI/Duo-v1)
[![GitHub](https://img.shields.io/badge/-GitHub-181717?logo=github&logoColor=white&labelColor=555)](https://github.com/inclusionAI/Duo)
[![Technical Report](https://img.shields.io/badge/-TechReport-526A78?logo=readthedocs&logoColor=white&labelColor=555)](https://github.com/inclusionAI/Duo/blob/main/assets/Duo_Technical_Report.pdf)<br>
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?logo=apache&logoColor=white&labelColor=555)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&labelColor=555)](https://www.python.org/downloads/)

</div>

**Duo** is a Reciprocal World Model that treats intelligence and physical reality as equally fundamental to a world. It continuously perceives audiovisual inputs while responding in real time, enabling full-duplex conversations with natural turn-taking and interruptions.

🚀 **Duo v1.2 is here!** It brings <img src="./assets/duo-quality.svg" align="absmiddle" alt="dramatically improved video quality" /> and supports <img src="./assets/duo-duration.svg" align="absmiddle" alt="infinite-length video generation" /> without visual degradation over time. Duo takes turns more naturally and answers questions about what it sees. [Streaming inference code](https://github.com/inclusionAI/Duo/tree/inference/vllm-omni-duo) is available now. The updated weights are scheduled for **December 28, 2026**. 👀 **Duo v2.0** is on the way. Stay tuned!

![Video conversations with Duo's realistic and animated avatars](./assets/Duo-github-teaser.avif)

## 🔥 News

- `2026/12/28`: 🚀 **Scheduled release of Duo v1.2 weights** for the [base](https://huggingface.co/inclusionAI/Duo-1.2-causal-base), [distilled](https://huggingface.co/inclusionAI/Duo-1.2-distill), and [quantized](https://huggingface.co/inclusionAI/Duo-1.2-distill-quant) models.
  - 🎬 Duo delivers dramatically improved video quality and can generate video indefinitely without losing visual detail over time. See [frames from a three-hour session](#infinite-length-video-generation).
  - 💬 Duo can improvise in conversation and knows when to stop speaking. It also answers questions about what it sees, such as “How many people are in the frame?”
  - 🎭 Duo v1.2 shows improved generalization across character types, including lifelike humans, talking animals, mythical creatures, and even everyday objects.
  - ⚡ Duo v1.2 introduces an upgraded interaction pipeline with more accurate speech recognition and a [redesigned web interface](#-interface-preview). New training-free features for event-driven interactions <sup>Coming soon</sup> will offer a preview of Duo v2.0.
- `2026/11/13`: Publish the [Duo paper on arXiv](https://arxiv.org/abs/2611.15131), introducing the Reciprocal World Model and our first implementation for full-duplex audiovisual interaction.
- `2026/11/13`: Release the [vLLM-Omni](https://github.com/inclusionAI/Duo/tree/inference/vllm-omni-duo) (Recommended) and [SGLang-Omni](https://github.com/inclusionAI/Duo/tree/inference/sglang-omni-duo) streaming pipelines for accelerated, online full-duplex deployment.
- `2026/11/13`: Release **Duo v1** with [Duo-1.0 causal](https://huggingface.co/inclusionAI/Duo-1.0-causal-base), [distilled](https://huggingface.co/inclusionAI/Duo-1.0-distill), and [quantized](https://huggingface.co/inclusionAI/Duo-1.0-distill-quant) model weights, plus [offline inference code](https://github.com/inclusionAI/Duo/tree/main) for research.

## ✨ Architecture

### Infinite-Length Video Generation

Duo v1.2 can keep generating video without a fixed duration limit. In these four frames from a **single three-hour session**, the speaker smiles, gestures, and tilts her head while her facial features and the coastline behind her remain consistent.

![Four frames of the same speaker by the coast at 00:00:17, 00:57:51, 02:23:54, and 03:00:05](./assets/duo-three-hour-timeline.svg)

### Duo Streaming Architecture

![Duo v1 architecture with Intent and Realization modules](./assets/Duo-architecture.gif)

**Duo introduces three key technical designs:**

- Leveraging autoregressive modeling for continuous interaction reasoning and participation decisions, rather than restricting it to instruction understanding for diffusion models.
- Constructing chunk-specific conditions and synchronizing tokens across Intent and Realization on a unified timeline. Module-specific attention masks enforce causal dependencies both within and across chunks, preventing access to future inputs.
- Mitigating distribution shift in both modules through dual rollout distillation, training on autoregressively generated Intent tokens and synthesized audiovisual histories from Realization.

See [Architecture](docs/architecture.md) for the causal visibility and clean commitment contract.

## 📦 Model Releases

| Version | Causal base | Distilled | Quantized | Features / Notes |
| --- | --- | --- | --- | --- |
| v1.0 | [Duo-1.0-causal-base](https://huggingface.co/inclusionAI/Duo-1.0-causal-base) | [Duo-1.0-distill](https://huggingface.co/inclusionAI/Duo-1.0-distill) | [Duo-1.0-distill-quant](https://huggingface.co/inclusionAI/Duo-1.0-distill-quant) | Real-time full-duplex audiovisual conversation. |
| v1.2 | [Duo-1.2-causal-base](https://huggingface.co/inclusionAI/Duo-1.2-causal-base) 🔄&nbsp;**Updated** | [Duo-1.2-distill](https://huggingface.co/inclusionAI/Duo-1.2-distill) | [Duo-1.2-distill-quant](https://huggingface.co/inclusionAI/Duo-1.2-distill-quant) | **Scheduled for Dec 28.** Higher video quality, continuous generation, natural dialogue, visual QA, and [more](#-news). |
| v2.0 | Coming soon | Coming soon | Coming soon | Event and visual interaction. |

## 💻 Interface Preview

Choose a character in **Focus** or **Grid** view, then start a full-duplex video call.

![Duo v1.2 in Focus view with the selected character in the center and a row of character thumbnails below](./assets/Duo-interface.webp)

## 🛠️ Requirements

- Linux and Python 3.10 or newer
- FFmpeg and FFprobe on `PATH`
- Two CUDA GPUs for the default offline configuration, one for Intent and the codecs and one for Realization
- Enough GPU memory for the selected released checkpoints
- The reference offline deployment uses separate model and speech environments because `qwen-asr` pins its own compatible Transformers version.

## 🚀 Installation

Clone the repository and create the model environment:

```bash
git clone --branch main https://github.com/inclusionAI/Duo.git
cd Duo
python -m venv .venv-model
source .venv-model/bin/activate
pip install --upgrade pip
# Install the PyTorch, TorchAudio, and TorchVision wheels matching your CUDA driver.
pip install -e '.[realization]'
# Install a compatible FlashAttention 2 wheel or build it with the CUDA toolkit.
pip install 'flash-attn>=2,<3' --no-build-isolation
deactivate
```

Create the speech environment:

```bash
python -m venv .venv-speech
source .venv-speech/bin/activate
pip install --upgrade pip
# Install the PyTorch wheel matching your CUDA driver.
pip install -e '.[speech]'
deactivate
```

The CUDA build tag matters in addition to the package version. Install PyTorch from the index matching the host driver before the editable install. Pip will keep a compatible already-installed build. The Intent worker requires FlashAttention 2. The offline Realization worker uses `sdpa`.

## 🤗 Download Checkpoints

For **Duo v1.2 streaming**, follow the [vLLM-Omni guide](https://github.com/inclusionAI/Duo/blob/inference/vllm-omni-duo/third_party/vllm-omni/apps/duo/README.md#duo-12-bundles). Use a fresh copy of the December 28 base bundle with `intent_adapter/adapters-384.pt` and `intent_adapter/serving.protocol.json`. Keep each distilled variant in its own directory.

For **offline inference**, download the complete [Duo-1.2-causal-base](https://huggingface.co/inclusionAI/Duo-1.2-causal-base) bundle. It already contains every model needed by offline inference, including speech recognition and forced alignment:

```bash
hf download inclusionAI/Duo-1.2-causal-base --local-dir weights
```

With `intent_protocol` set to `auto`, the offline demo selects the bundled serving protocol for Intent v2.1.3 and checks it against `protocol_manifest.json`. Keep both files. The updated bundle enables the C2 attention adapter in `clock_off` mode, the v2 video prompt and the video budget recorded by training. Earlier bundles use their original protocol.

For **Duo 1.2 distilled inference**, keep the base in `weights/`. Download the selected variant into a separate directory. The BF16 adapter needs a link to the matching base backbone. Run the following commands from the repository root on Linux.

```bash
hf download inclusionAI/Duo-1.2-distill --local-dir weights-distill
ln -s "$PWD/weights/realization/backbone" weights-distill/realization/backbone
# For the quantized variant, use this download instead. No backbone link is required.
# hf download inclusionAI/Duo-1.2-distill-quant --local-dir weights-quant
```

Set `weights.realization` in `configs/inference.json` to `weights-distill/realization` or `weights-quant/realization`. Leave the remaining paths pointed at the shared base. The default `weights/realization` selects the causal base.

To run the 1.0 distilled or quantized Realization, start with an empty `weights` directory. Download the 1.0 causal bundle and then overlay the selected Realization weights onto the same directory:

```bash
hf download inclusionAI/Duo-1.0-causal-base --local-dir weights
hf download inclusionAI/Duo-1.0-distill --local-dir weights
# Or: hf download inclusionAI/Duo-1.0-distill-quant --local-dir weights
```

To store the bundle elsewhere, change `--local-dir` and update the model paths in `configs/inference.json`. A DCP-based bundle has this directory layout:

```text
weights/
├── realization/
│   ├── complete.json
│   ├── dcp/
│   │   ├── .metadata
│   │   └── *.distcp
│   └── backbone/                 # when referenced by complete.json
├── intent/                       # base Intent processor and model
├── intent_adapter/               # Intent tokenizer and adapter
│   ├── protocol_manifest.json   # Realization training identity
│   ├── serving.protocol.json    # Duo 1.2 serving metadata
│   └── adapters-384.pt           # Duo 1.2 Intent C2 weights
├── codec/
│   ├── video_vae/model.safetensors
│   └── audio_vae/diffusion_pytorch_model.safetensors
└── speech/
    ├── recognizer/
    └── forced-aligner/
```

**Restoring missing DCP metadata for the same revision.** If the offline runtime reports `Realization checkpoint file is missing: dcp/.metadata`, download the updated `realization/dcp/.metadata` and `realization/complete.json` from the same model revision on Hugging Face or ModelScope. Copy both files into their original paths in your local bundle, keeping the existing `*.distcp` shards. The leading dot makes `.metadata` hidden in some file browsers. This update applies to Duo-1.2-causal-base, Duo-1.0-causal-base, and Duo-1.0-distill. [See issue #1](https://github.com/inclusionAI/Duo/issues/1).

The runtime reads every weight locally and does not download models at startup. Keep `realization_family` set to `auto`; the manifest selects `student` for causal checkpoints and `realization` for distilled checkpoints. Release manifests also select the validated sampler defaults: 50 Euler steps with flow shift 1.0 for causal-base, and 4 Euler steps with flow shift 5.0 for distilled models. The quantized release is dequantized by the portable offline runtime; optimized FP8 execution is provided by the dedicated serving branches.

## 🎮 Run the Offline Demo

Copy and edit the example configuration:

```bash
cp configs/inference.example.json configs/inference.json
```

Set the three Python executables in `configs/inference.json`. A typical setup is:

```json
{
  "executables": {
    "realization_python": ".venv-model/bin/python",
    "intent_python": ".venv-model/bin/python",
    "speech_python": ".venv-speech/bin/python",
    "ffmpeg": "ffmpeg",
    "ffprobe": "ffprobe"
  }
}
```

Set the local model directories in the same file. Absolute paths are accepted:

```json
{
  "weights": {
    "realization": "/models/duo/realization",
    "realization_family": "auto",
    "intent": "/models/duo/intent",
    "intent_adapter": "/models/duo/intent_adapter",
    "intent_protocol": "auto",
    "codec": "/models/duo/codec",
    "speech_recognizer": "/models/duo/speech/recognizer",
    "forced_aligner": "/models/duo/speech/forced-aligner"
  }
}
```

Launch the demo with your configuration:

```bash
.venv-model/bin/python run_demo.py --config configs/inference.json --port 4173
```

Open <http://127.0.0.1:4173/video/index.html>, then record or upload an MP4/WebM video to generate and play Duo's audiovisual response. If you deploy behind a reverse proxy, set `DUO_PUBLIC_URL` to the public demo URL before launch. You can also explore the interface in [preview mode](docs/frontend.md#preview-mode) without loading model weights.

![Duo offline demo console showing video recording, playback, and inference progress](./assets/console.png)

## ⚙️ Configuration

`configs/inference.example.json` controls executables, weight locations, GPU assignment, resolution, seed, sampler steps, and the Case catalog. Relative paths are resolved from the repository root. Runtime output is written to the configured runtime directory, which is ignored by Git.


## 🗂️ Repository Layout

```text
Duo/
├── configs/               # offline runtime and Case configuration
├── demo/                  # browser frontend
├── docs/                  # architecture and frontend integration notes
├── duo/
│   ├── data/              # inference sequence materialization
│   ├── inference_runtime/ # multi-GPU offline execution engine
│   ├── models/            # Intent, Realization, and codecs
│   ├── preprocessing/     # ASR, alignment, and user-video preparation
│   ├── runtime/           # distributed inference/checkpoint utilities
│   └── serving/           # HTTP API, sessions, media publication
├── tests/                 # CPU regression and release-safety tests
└── run_demo.py            # end-to-end offline launcher
```


## 🤗 Acknowledgements

We thank the [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) and [Qwen](https://github.com/QwenLM) teams for their models and research. We also thank the [Hugging Face](https://huggingface.co/), [vLLM](https://github.com/vllm-project/vllm) (especially [vLLM-Omni](https://github.com/vllm-project/vllm-omni)), and [SGLang](https://github.com/sgl-project/sglang) (especially [SGLang-Omni](https://github.com/sgl-project/sglang-omni)) communities.

## 📝 Citation

If you use Duo in your research, please cite:

```bibtex
@misc{cao2026duoreciprocalworldmodel,
  title         = {Duo: A Reciprocal World Model for Full-Duplex Interaction},
  author        = {Hengyuan Cao and Biao Gong and Guoshan Lu and Qiyuan Zhang and Lin Liu and Yiding Tian and Yilei Jiang and Yuxin Ma and Chengzhang Wu and Kun Chen and Yiqian Xie and Ting Liu and Xin Zheng and Xijun Gu and Tianren Ma and Jiancheng Pan and Chi Zhang and Xuzhe Zheng and Siyi Li and Zhenzhong Lan},
  year          = {2026},
  eprint        = {2611.15131},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.15131}
}
```


## 📄 License

This project is released under the [Apache 2.0 License](LICENSE). Third-party components retain their original notices and licenses beside their source.
