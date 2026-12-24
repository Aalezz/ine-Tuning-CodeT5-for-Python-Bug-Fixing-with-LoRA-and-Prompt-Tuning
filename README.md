# Fine-tuning CodeT5 for Python bug fixing with LoRA

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/ine-Tuning-CodeT5-for-Python-Bug-Fixing-with-LoRA-and-Prompt-Tuning/blob/main/colab.ipynb)

Fine-tunes [CodeT5-base](https://huggingface.co/Salesforce/codet5-base) on 70 real Python bug fixes and compares it with the original model on 20 fixes it has not seen, using three prompt wordings.

## Results

| On the 20 held-out fixes | BLEU | Exact fixes |
|---|---|---|
| CodeT5-base, original | 0.6 | 0 of 20 |
| **CodeT5-base + LoRA** | **52.9** | 0 of 20 |
| Returning the buggy code unchanged | 93.7 | 0 of 20 |

Trained in Colab on a T4. The numbers are for the best of the three wordings and are saved in [`results.json`](results.json).

**What this shows**

- Fine-tuning made a large difference. The original model's output has almost nothing in common with the correct code, while the trained one writes the function back.
- It does not fix bugs yet. It got none of the 20 right, and it scores below doing nothing, because it drops or damages lines while copying. The Colab notebook prints three examples.
- The wording of the prompt hardly matters: the three wordings score 51.9, 52.3 and 52.9.
- 70 examples teach the format of the task, not how to repair code. Validation loss was lowest at epoch 11 of 30 and rose after that, so training for longer on this data would not help.

Most fixes change only a few lines, so doing nothing already scores 93.7 BLEU. That is why the table shows it: without that row, 52.9 would look like a good result.

## Run it

```bash
pip install -r requirements.txt
python finetune.py
```

A GPU is strongly recommended. On a free Colab T4 it takes about 15 minutes; use the badge above. The LoRA adapters are saved in `adapters/`.

```python
from peft import PeftModel
from transformers import T5ForConditionalGeneration

from finetune import load_tokenizer

base = T5ForConditionalGeneration.from_pretrained("Salesforce/codet5-base")
model = PeftModel.from_pretrained(base, "adapters")
tokenizer = load_tokenizer("Salesforce/codet5-base")
```

## How it works

- **LoRA** trains small added matrices (rank 8, on the query and value layers, 0.4% of the model) and leaves the original weights unchanged.
- **Validation.** 10 more examples decide which epoch is kept, so the test set is used only once.
- **Prompts.** Training mixes three wordings at random, and each is then scored separately, so the comparison does not favour one of them.
- **Test.** `pytest` runs the whole script on a tiny random model, with no download or GPU.

## Data and limits

- `bug_fixes.jsonl` holds 100 fixes curated from the PyTraceBugs data set, each with the buggy code, the fixed code and the error type.
- 20 test examples is very few. One more correct fix moves exact match by 5 points, so treat any result as a first signal.
- 6 of the 20 correct fixes are longer than the 512-token limit, so the model could not match them.
- The code is compared as text and is not run, so a different but correct fix counts as wrong.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io) · MIT License
