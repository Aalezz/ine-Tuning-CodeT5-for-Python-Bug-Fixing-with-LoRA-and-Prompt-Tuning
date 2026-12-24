# Fine-tuning CodeT5 for Python bug fixing with LoRA

Fine-tunes [CodeT5-base](https://huggingface.co/Salesforce/codet5-base) on 80 real Python bug fixes and compares it with the original model on 20 fixes it has not seen, using three prompt wordings.

## Results

| On the 20 held-out fixes | Exact match | BLEU |
|---|---|---|
| Returning the buggy code unchanged | 0% | **93.7** |
| CodeT5-base, original | not measured yet | not measured yet |
| CodeT5-base + LoRA | not measured yet | not measured yet |

The first row is the reason to be careful here: most fixes change only a few lines, so doing nothing already scores 93.7 BLEU. A model is only useful if it beats that, and exact match says more than BLEU.

An earlier version of this project trained and evaluated on the same 100 examples, so its scores did not show how well the model fixes new bugs. The script now keeps a separate test set. Run it to fill in the table: it writes `results.json`.

## Run it

```bash
pip install -r requirements.txt
python finetune.py
```

A GPU is strongly recommended; a free Colab T4 is enough to try it. The LoRA adapters are saved in `adapters/`.

```python
from peft import PeftModel
from transformers import AutoTokenizer, T5ForConditionalGeneration

base = T5ForConditionalGeneration.from_pretrained("Salesforce/codet5-base")
model = PeftModel.from_pretrained(base, "adapters")
tokenizer = AutoTokenizer.from_pretrained("Salesforce/codet5-base")
```

## How it works

- **LoRA** trains small added matrices (rank 8, on the query and value layers) and leaves the original weights unchanged.
- **Prompts.** Training mixes three wordings at random, and each is then scored separately, so the comparison does not favour one of them.
- **Test.** `pytest` runs the whole script on a tiny random model, with no download or GPU.

## Data and limits

- `bug_fixes.jsonl` holds 100 fixes curated from the PyTraceBugs data set, each with the buggy code, the fixed code and the error type.
- 20 test examples is very few. One more correct fix moves exact match by 5 points, so treat any result as a first signal.
- The code is compared as text and is not run, so a different but correct fix counts as wrong.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io) · MIT License
