"""Run the whole script on a tiny, randomly initialised T5 so no download or GPU is needed."""
import json

import pytest
from tokenizers import ByteLevelBPETokenizer, Tokenizer, models, pre_tokenizers, trainers
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from finetune import ROOT, TEMPLATES, load_split, load_tokenizer, main, score

DATA = ROOT / "bug_fixes.jsonl"


def test_split_has_no_shared_examples_and_is_stable():
    train, test = load_split(DATA)
    assert len(train) + len(test) == 100 and len(test) == 20
    assert not {e["buggy_code"] for e in train} & {e["buggy_code"] for e in test}
    assert load_split(DATA)[1] == test


def test_score():
    examples = [{"fixed_code": "return a + b"}, {"fixed_code": "return a - b"}]
    assert score(["return a + b", "return 1"], examples)["exact_match"] == 0.5


def test_tokenizer_files_in_the_old_format_of_codet5_can_be_read(tmp_path):
    code = "def add(a, b):\n    return a + b\n"
    special = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator([code] * 20, vocab_size=300, special_tokens=special)
    tokenizer.save_model(str(tmp_path))
    extra = [{"content": f"<extra_id_{i}>", "lstrip": True, "rstrip": False, "single_word": False, "normalized": True}
             for i in range(99, -1, -1)]
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"additional_special_tokens": extra}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "t5"}))
    loaded = load_tokenizer(str(tmp_path))
    assert loaded.decode(loaded(code)["input_ids"], skip_special_tokens=True) == code


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    special = ["<pad>", "</s>", "<unk>"]
    texts = [json.loads(line)["fixed_code"] for line in DATA.read_text().splitlines()]
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=special))
    tokenizer.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(folder)
    config = T5Config(
        vocab_size=len(tokenizer.get_vocab()), d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
    )
    T5ForConditionalGeneration(config).save_pretrained(folder)
    return folder


def test_whole_run(tiny_model, tmp_path):
    report = main([
        "--model", str(tiny_model), "--output", str(tmp_path / "adapters"), "--results", str(tmp_path / "results.json"),
        "--epochs", "1", "--max-tokens", "32",
    ])
    assert set(report["original"]) == set(report["fine_tuned"]) == set(TEMPLATES)
    assert 0 < report["trainable_parameters_percent"] < 100
    assert (tmp_path / "adapters" / "adapter_config.json").exists()
    assert json.loads((tmp_path / "results.json").read_text()) == report
