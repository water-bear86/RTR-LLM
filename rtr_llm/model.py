"""Pinned local inference. Discord data never enters the download path."""

import hashlib
import json
import os
from pathlib import Path

from .task import ACTIONS, prompt

MANIFEST = json.loads(Path(__file__).with_name("weights.json").read_text())
DEMO = (
    (
        "Hal: I voiced the ship horn in the play. Gil, I want the ironic award speech we agreed on",
        "A",
    ),
    ("Hal: which part are you reacting to? the sound effect or my solo?", "B"),
    (
        "Hal: it's been a month of horn memes about my singing. I begged you yesterday to give it a rest.",
        "C",
    ),
)
REPLY = "Gil: another flawless performance from the human foghorn"


class ReviewNeeded(ValueError):
    """The available text cannot be responsibly scored."""


def verify(folder, files):
    for filename, expected in files.items():
        with (folder / filename).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(
                f"Checksum mismatch for {filename}. Repair the cache before continuing."
            )
    return folder


def download(offline=False):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    paths = {}
    for name, spec in MANIFEST.items():
        directory = snapshot_download(
            repo_id=spec["model"],
            revision=spec["revision"],
            allow_patterns=list(spec["files"]),
            token=False,
            local_files_only=offline,
            max_workers=3,
        )
        paths[name] = verify(Path(directory), spec["files"])
    return paths


def valid_input(history, latest):
    if (
        not isinstance(latest, str)
        or not latest.strip()
        or not isinstance(history, str)
    ):
        raise ReviewNeeded("Select a nonempty text message.")
    if len(history) + len(latest) > 6000:
        raise ReviewNeeded("Too much context for this model. Review manually.")
    return prompt(history, latest)


class Moderator:
    def __init__(self, offline=False):
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError(
                "Use a CUDA GPU with native BF16 support and a compatible PyTorch build."
            )
        paths = download(offline)
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.tokenizer = AutoProcessor.from_pretrained(
            paths["base"], local_files_only=True, trust_remote_code=False
        ).tokenizer
        symbols = [self.tokenizer.encode(x, add_special_tokens=False) for x in ACTIONS]
        if symbols != [[1065], [1066], [1067], [1068]]:
            raise RuntimeError("Unexpected action token mapping.")
        self.symbols = [s[0] for s in symbols]
        model = (
            AutoModelForImageTextToText.from_pretrained(
                paths["base"],
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )
        self.model = PeftModel.from_pretrained(
            model, str(paths["adapter"]), local_files_only=True, is_trainable=False
        ).eval()

    def score(self, history, latest):
        import torch

        messages = valid_input(history, latest)
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        if not ids or ids[-1] != 4 or len(ids) >= 768:
            raise ReviewNeeded("Outside the tested context window. Review manually.")
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            logits = self.model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=1,
            ).logits
            values = logits[0, -1, self.symbols].float()
            if not torch.isfinite(values).all().item():
                raise ReviewNeeded("Invalid scores. Review manually.")
            if (values == values.max()).sum().item() != 1:
                raise ReviewNeeded("Tied scores. Review manually.")
            return tuple(ACTIONS)[values.argmax().item()]
