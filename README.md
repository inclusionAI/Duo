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
| v1.2 | [Duo-1.2-causal-base](https://huggingface.co/inclusionAI/Duo-1.2-causal-base) 🔄&nbsp;**Updated** | [Duo-1.2-distill](https://huggingface.co/inclusionAI/Duo-1.2-distill) 🚀&nbsp;**New** | [Duo-1.2-distill-quant](https://huggingface.co/inclusionAI/Duo-1.2-distill-quant) 🚀&nbsp;**New** | **Scheduled for Dec 28.** Higher video quality, continuous generation, natural dialogue, visual QA, and [more](#-news). |
| v2.0 | Coming soon | Coming soon | Coming soon | Event and visual interaction. |

## 💻 Interface Preview

Choose a character in **Focus** or **Grid** view, then start a full-duplex video call.

![Duo v1.2 in Focus view with the selected character in the center and a row of character thumbnails below](./assets/Duo-interface.webp)

## 🛠️ Requirements

This branch serves Duo in real time with [vLLM-Omni](https://github.com/vllm-project/vllm-omni). For offline inference, see [main](https://github.com/inclusionAI/Duo/tree/main).

- Linux, Python 3.12, a compatible NVIDIA driver, CUDA toolkit with `nvcc`, and a C/C++ compiler
- Eight NVIDIA GPUs for the supplied profile, with Intent TP4, Realization TP8 and four Codec lanes
- FFmpeg on `PATH` for uploaded videos and recordings
- Node.js 22.12+ and npm for the optional [Duo Studio](third_party/vllm-omni/apps/duo/studio/README.md) interface shown above
- HTTPS or localhost for browser camera and microphone access

## 🚀 Installation

Clone the streaming branch and create separate Python environments for the engine and gateway. The [deployment guide](docs/deployment.md#install) lists the reference CUDA and Python dependencies.

```bash
git clone --branch inference/vllm-omni-duo https://github.com/inclusionAI/Duo.git
cd Duo
python3.12 -m venv .venv-engine
.venv-engine/bin/python -m pip install 'setuptools>=77,<81' 'setuptools-scm>=8' wheel
VLLM_OMNI_TARGET_DEVICE=cuda VLLM_OMNI_VERSION_OVERRIDE=0.0.0.dev0 \
  .venv-engine/bin/python -m pip install --no-build-isolation \
  -e third_party/vllm-omni -r requirements-serving.txt

python3.12 -m venv .venv-web
.venv-web/bin/python -m pip install -r third_party/vllm-omni/apps/duo/requirements-web.txt
```

## 🤗 Download Checkpoints

Use the Hugging Face CLI to download the **complete, updated Duo 1.2 causal base** into a fresh directory. All three variants share its Intent, speech recognizer and codecs. Check that `intent_adapter/` contains both `serving.protocol.json` and `adapters-384.pt` for [Intent v2.1.3](docs/intent-c2-clock-off.md). Only use trusted checkpoints because the launcher enables `trust_remote_code`.

```bash
hf download inclusionAI/Duo-1.2-causal-base --local-dir models/Duo-1.2-causal-base
# For the four-step example below, also download the distilled model.
hf download inclusionAI/Duo-1.2-distill --local-dir models/Duo-1.2-distill
# For FP8, use this model instead of the BF16 distilled model.
# hf download inclusionAI/Duo-1.2-distill-quant --local-dir models/Duo-1.2-distill-quant
```

Keep each variant in its own directory. Select one Realization argument when preparing the runtime.

| Model | Steps | Flow shift | Realization argument |
| --- | ---: | ---: | --- |
| Causal base | 50 | 1 | `--realization-dcp models/Duo-1.2-causal-base` |
| Distilled (BF16) | 4 | 5 | `--realization-dcp models/Duo-1.2-distill` |
| Quantized (FP8) | 4 | 5 | `--fp8-transformer models/Duo-1.2-distill-quant` |

For Duo 1.0, follow the [earlier checkpoint layout](docs/deployment.md#arrange-the-model-files).

## 🎮 Run the Streaming Demo

Run the following commands from the repository root. Choose a new runtime directory and keep the downloaded models in place. The runtime links to their files.

```bash
APP=third_party/vllm-omni/apps/duo
PRESETS="$APP/assets/personas"
.venv-engine/bin/python "$APP/prepare.py" \
  --runtime-dir "$PWD/runtime/duo-1.2" \
  --model-root "$PWD/models/Duo-1.2-causal-base" \
  --realization-dcp "$PWD/models/Duo-1.2-distill" \
  --personas-dir "$PRESETS" \
  --reference-image "$PRESETS/portraits/seaside/portrait.jpg" \
  --reference-latent "$PRESETS/portraits/seaside/reference.pt" \
  --engine-python "$PWD/.venv-engine/bin/python" \
  --web-python "$PWD/.venv-web/bin/python"
```

Check GPU placement and memory settings in `runtime/duo-1.2/deploy.yaml`. Start the engine in the first terminal.

```bash
bash runtime/duo-1.2/serve.sh
```

In a second terminal at the repository root, build Studio and start the gateway. To use only the Classic interface, skip the first two lines.

```bash
(cd third_party/vllm-omni/apps/duo/studio && npm ci && npm run build)
export DUO_STUDIO_DIR="$PWD/third_party/vllm-omni/apps/duo/studio/dist"
bash runtime/duo-1.2/run-web.sh
```

Wait for [gateway status](http://localhost:18080/status) to report `ready`. Open [Duo](http://localhost:18080/), select a character and start a call or upload a video. The demo supports one active session per replica by default. Restrict access to trusted users because recordings and shared preferences are accessible through the gateway.

## ⚙️ Configuration and Reference

- [Runtime setup, custom reference images, ASR and microphone controls](third_party/vllm-omni/apps/duo/README.md)
- [Serving architecture and protocol](third_party/vllm-omni/docs/serving/duo.md)
- [Model compatibility](docs/model-configuration.md) and [FP8 setup](docs/fp8.md)
- [Known limitations](docs/limitations.md) and [vLLM-Omni license](third_party/vllm-omni/LICENSE)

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
