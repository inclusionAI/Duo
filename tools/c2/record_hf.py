"""Record the delivered HF replay for teacher-forced vLLM comparisons."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle.resolve()))
    import infer as ref

    data = json.loads((args.bundle / "hlm.json").read_text())
    data["input"] = str((args.bundle / data["input"]).resolve())
    for row in data["rows"]:
        row.setdefault("prefilled_wait", False)
    data.update(origin="video", arms={"latest": {"rows": data["rows"]}})
    device = torch.device("cuda:0")
    engine, arms = ref.load_model(device)
    feed = [
        (r, ids, {k: v.to(device) for k, v in pix.items()}, h)
        for r, ids, pix, h in ref.inputs(data, ref.processor())
    ]
    steps = []

    def record(module, inputs, kwargs):
        steps.append(
            dict(
                ids=kwargs["input_ids"][0].cpu(),
                positions=kwargs["position_ids"][1:, 0].cpu(),
                video={
                    k: v.cpu()
                    for k, v in kwargs.items()
                    if k in ("pixel_values_videos", "video_grid_thw")
                },
            )
        )

    def record_logits(module, inputs, output):
        steps[-1]["logits"] = output[0].detach().cpu()

    def record_hidden(module, inputs, output):
        if len(steps) == 1:
            steps[0]["h50"] = output[0].detach().cpu()

    def record_branch(module, inputs, output):
        if len(steps) == 1:
            steps[0]["dq"], steps[0]["dk"] = [x[0].detach().cpu() for x in output]

    def record_kv(module, inputs, kwargs, output):
        if len(steps) == 1:
            layer = kwargs["past_key_values"].layers[56]
            steps[0]["kv"] = (
                torch.cat((layer.keys, layer.values), -1)[0].transpose(0, 1).cpu()
            )

    engine.net.model.register_forward_pre_hook(record, with_kwargs=True)
    engine.net.model.register_forward_hook(record_kv, with_kwargs=True)
    engine.net.lm_head.register_forward_hook(record_logits)
    engine.text.layers[49].register_forward_hook(record_hidden)
    arms["clock_off"][0].register_forward_hook(record_branch)
    rows = ref.evaluate(engine, "clock_off", arms["clock_off"], feed, device)
    result = dict(
        prefix=feed[0][3],
        steps=steps,
        rows=rows,
        vid=ref.vid,
        forbidden=ref.mask.forbidden_token_ids(ref.tok),
        vocab=len(ref.tok),
    )
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    print(
        "HF recorded", len(rows), "blocks,", len(steps), "steps", steps[0]["h50"].shape
    )


if __name__ == "__main__":
    main()
