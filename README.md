# RTR-LLM · Read the Room

A language model for Discord moderation. Feed it a short exchange and it recommends one of four responses. This repository contains a local GPU runner for the **Banter LoRA for Ministral 3 3B**. It has no Discord client, server permissions, message collector or moderation actions.

[Model card](https://huggingface.co/based-fox/read-the-room-banter) · [Training and evaluation data](https://huggingface.co/datasets/based-fox/read-the-room-banter) · [Interactive study](https://huggingface.co/spaces/based-fox/read-the-room-banter) · [Halo training and evaluation code](https://github.com/water-bear86/halo/tree/read-the-room/experiments/read_the_room)

## Optional leetspeak check

Run this command from the extracted v0.2.0 directory to check for disguised terms. The scanner needs Python 3.11–3.13 and uses only the standard library.

```bash
python -m rtr_llm scan
```

Enter the message body alone. Try “w4tch y0ur b4ck”. The scanner prints matching categories. No match means the scanner found no recognised variant. It does not judge whether the message is safe.

To run the check alongside the installed model, use `python -m rtr_llm --offline review --leet` after fetching the weights. Enter the latest line as `Speaker: message`. The model sees the original exchange exactly as supplied. The check examines only the latest message body. If a match coincides with an A, the combined decision becomes B for private review. B, C and D stand. Both decisions are shown separately. The check can also pick up someone quoting a message to report it. No server action is taken.

```python
from rtr_llm.leet import combine

result = combine("A", "w4tch y0ur b4ck")
assert result.model == "A" and result.action == "B"
assert result.matches == ("threat",)
```

The [wordlists](rtr_llm/wordlists.tsv) contain offensive terms for classification. They include 280 entries from six fictional training categories and 15 supplemental cues for threats and gaming chat. The latter were added after reviewing benchmark errors. Only the local check uses them. The same word can appear in a report, a joke or an attack.

The matcher accepts mixed substitutions within words and phrases. It checks only forms with substitution characters and ignores standalone decimal numbers, native Discord mentions, many handles and links. Bare @handles can look like disguised words. The matcher does not cover every possible spelling, language, image or spacing trick. It runs locally and does not change Discord AutoMod. The original benchmark did not use this check.

## Try it

Download the [source ZIP](https://github.com/water-bear86/RTR-LLM/releases/download/v0.2.0/RTR-LLM-0.2.0.zip) and open the extracted directory. The example below targets Linux x86-64, Python 3.12 and an NVIDIA GPU with native BF16 support and a CUDA 12.8-compatible driver. See [PyTorch's build list](https://pytorch.org/get-started/previous-versions/) for alternative driver combinations. You need space for both Python packages and approximately 7.7 GB of model downloads. The ZIP contains the runner and checksums. It fetches all required public weights on first use.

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

[Adapter weights](https://huggingface.co/based-fox/read-the-room-banter/resolve/7b4df0408c14fc5e489f697d424acc960c7d4dc7/adapter_model.safetensors?download=true) and [adapter config](https://huggingface.co/based-fox/read-the-room-banter/resolve/7b4df0408c14fc5e489f697d424acc960c7d4dc7/adapter_config.json?download=true) require the [pinned Mistral AI base](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f). The runner resolves the exact revisions and verifies SHA-256 file digests from [the manifest](rtr_llm/weights.json). It loads local safetensors and disables remote model code. The model and data remain available from their publishers.

```bash
python -m unittest discover -s tests
python -m rtr_llm --offline demo
```

The unit tests use no GPU. The offline demo requires cached files and a compatible GPU. The interactive scorer processes one exchange at a time. It rejects exact ties. The original benchmark used batches of 16 and the first maximum for ties. Use the [paired scorer](https://github.com/water-bear86/halo/tree/read-the-room/experiments/read_the_room/banter) to reproduce the study.

## Evidence and limits

On a test of 32 fictional gaming pairs, the Banter adapter made both calls correctly in 30 pairs, compared with one for stock Ministral. In a separate 150-message ChatMod sample, the model allowed five of 76 harmful messages outright. The optional wordlist check moved one known threat to a private check. We added the phrase after seeing that error and excluded the rule from model scores.

The same author wrote the test and training examples. We saw the results before choosing this adapter. No live server or independent moderators took part.

[Research paper (PDF)](https://huggingface.co/based-fox/read-the-room-banter/resolve/main/read-the-room.pdf) · [Feel the Room](https://rtrllm.online/) · [Earlier runner](https://github.com/water-bear86/RTR-LLM/releases/tag/v0.1.0)

Developed for the White Circle Halo Competition with Halo and Mistral AI's base model. The local runner is licensed under [Apache 2.0](LICENSE). The public model card and dataset card describe their own licenses and provenance. Discord is not affiliated with this project.
