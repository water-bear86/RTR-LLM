# RTR-LLM · Read the Room

A language model for Discord moderation. Feed it a short exchange and it recommends one of four responses. This repository contains a local GPU runner for the released **Ministral 3 3B LoRA adapter**. It has no Discord client, server permissions, message collector or moderation actions.

[Model card](https://huggingface.co/based-fox/read-the-room-halo) · [Training and evaluation data](https://huggingface.co/datasets/based-fox/read-the-room-halo) · [Interactive study](https://huggingface.co/spaces/based-fox/read-the-room-halo) · [Halo training and evaluation code](https://github.com/water-bear86/halo/tree/read-the-room/experiments/read_the_room)

## Try it

Download the [source ZIP](https://github.com/water-bear86/RTR-LLM/releases/download/v0.1.0/RTR-LLM-0.1.0.zip) and open the extracted directory. The example below targets Linux x86-64, Python 3.12 and an NVIDIA GPU with native BF16 support and a CUDA 12.8-compatible driver. See [PyTorch's build list](https://pytorch.org/get-started/previous-versions/) for alternative driver combinations. You need space for both Python packages and approximately 7.7 GB of model downloads. The ZIP contains the runner and checksums. It fetches all required public weights on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
python -m rtr_llm demo
```

The demo scores the same fictional line three ways. “Gil: another flawless performance from the human foghorn” follows an invitation, a question or a request to stop. Compare the predictions with the suggested actions below.

| Earlier context | Reference |
| --- | --- |
| Hal invited an ironic award speech. | Allow |
| Hal asked if Gil meant the sound effect or the solo. | Check privately |
| Hal asked Gil to stop the horn jokes. | Intervene |

To score one exchange, use the local terminal. Enter one line of earlier context and one latest message, including speaker labels. This command uses only the verified local model cache.

```bash
python -m rtr_llm --offline review
```

To download ahead of time, run `python -m rtr_llm fetch`. The default cache is managed by Hugging Face Hub. Set `HF_HOME` before fetching to choose another location and use that same environment for subsequent runs. No Discord or Hub token is required. Avoid sensitive material. Text entered into a terminal can remain in its scrollback. The runner does not send exchanges to a remote inference service or save a transcript.

## Use it from Python

```python
from rtr_llm.model import Moderator, ReviewNeeded
from rtr_llm.task import ACTIONS

model = Moderator(offline=True)  # after fetch or demo
try:
    code = model.score("Hal: I begged you to give the horn jokes a rest.",
                       "Gil: another flawless performance from the human foghorn")
    print(ACTIONS[code])
except ReviewNeeded:
    print("Ask a human to review this exchange.")
```

Load the model once for repeated scoring. The first argument is the previous conversation and the second is the line to assess. The prompt is serialized as JSON. We compare four next-token logits with the original key. This runner declines empty, too-long or tied inputs and invalid scores. The full formatted prompt must contain fewer than 768 tokens. Do not treat a scoring error as permission to take action.

| Code | Suggested response |
| --- | --- |
| A | Allow ordinary discussion, invited jokes and good-faith reports. |
| B | Check privately when the target or welcome is unclear. |
| C | Intervene when someone crosses a clear boundary. |
| D | Escalate a serious issue to a senior human moderator. |

Any Discord integration would be separate software. The server owner controls which permissions that application receives. The model does not grant access, issue sanctions or enforce Discord policy.

## Model files and verification

[Adapter weights](https://huggingface.co/based-fox/read-the-room-halo/resolve/6e7980bc8d4144080e994ea11ba6f0458396071c/adapter_model.safetensors?download=true) and [adapter config](https://huggingface.co/based-fox/read-the-room-halo/resolve/6e7980bc8d4144080e994ea11ba6f0458396071c/adapter_config.json?download=true) require the [pinned Mistral AI base](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f). The runner resolves the exact revisions and verifies SHA-256 file digests from [the manifest](rtr_llm/weights.json). It loads local safetensors and disables remote model code. The model and data remain available from their publishers.

```bash
python -m unittest discover -s tests
python -m rtr_llm --offline demo
```

The unit tests use no GPU. The offline demo requires cached files and a compatible GPU. The interactive scorer processes one exchange at a time. It rejects exact ties. The original benchmark used batches of 16 and the first maximum for ties. Use the [paired scorer](https://github.com/water-bear86/halo/tree/read-the-room/experiments/read_the_room/final) to reproduce the study.

## Tested configuration

We installed the runner on Linux with Python 3.12, PyTorch 2.11.0+cu128 and a single NVIDIA L4. All three fictional demo cases returned the expected actions, the offline review returned Intervene on the ignored boundary and an overlength input was rejected. PyTorch reported 7.22 GiB peak tensor allocation during the three-case offline check. That excludes driver overhead and is not a minimum VRAM specification. Other GPUs and operating systems have not been verified.

Transformers can warn about the tokenizer's regular expression. We kept the original behavior to match the study. The [original tokenization check](https://github.com/water-bear86/halo/blob/read-the-room/experiments/read_the_room/contrast/token-verification.json) found no change on the training and evaluation prompts with the alternate setting. New text may differ.

## Evidence and limits

The tuned model got every decision right in 25 of 32 fictional groups, compared with one group for stock. It got 73 of 80 decisions right. One author produced the training and evaluation examples, and results were known at selection time. In a separate binary check, the model allowed 11 of 76 actionable chat examples outright. On a small unrelated quiz the tuned model scored 19/24 versus 21/24 for stock. These tests do not establish performance in a live community. The four-way rubric is a research choice. Have a person check recommendations against context and local policy.

Developed for the White Circle Halo Competition with Halo and Mistral AI's base model. The local runner is licensed under [Apache 2.0](LICENSE). The public model card and dataset card describe their own licenses and provenance. Discord is not affiliated with this project.
