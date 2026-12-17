"""The errors that spoiled the first models, checked on a tiny model."""
import argparse
import json

import pytest

TOKENS = {"bos": 2, "start_of_turn": 106, "end_of_turn": 107, "newline": 108, "eos": 1}


@pytest.fixture
def cpu_arguments(monkeypatch):
    """Replace only what needs a GPU (optimizer) and make the steps large enough to see."""
    import transformers

    from src import dpo_train, sft_train

    real = transformers.TrainingArguments

    def arguments(**kwargs):
        kwargs.update(use_cpu=True, optim="adamw_torch", logging_steps=1, disable_tqdm=True,
                      learning_rate=kwargs["learning_rate"] * 100)
        return real(**kwargs)

    monkeypatch.setattr(dpo_train, "TrainingArguments", arguments)
    monkeypatch.setattr(sft_train, "TrainingArguments", arguments)


def dpo_args(root, out, data="a", **changes):
    values = dict(
        base_model=str(root / "base"), sft_model_path=str(root / "sft"),
        dataset_path=str(root / f"{data}.jsonl"), output_dir=str(out), batch_size=1,
        gradient_accumulation_steps=4, learning_rate=5e-6, epochs=1, beta=0.1, loss_type="sigmoid",
        resume=False, max_steps=-1, save_steps=3, save_total_limit=0, exclude_path=None,
        stop_at=None, seed=42,
    )
    return argparse.Namespace(**{**values, **changes})


def history(folder):
    return json.loads((folder / "trainer_state.json").read_text())["log_history"]


def weights(folder):
    from safetensors.torch import load_file
    return load_file(folder / "adapter_model.safetensors")


def same(a, b):
    return a.keys() == b.keys() and all(a[k].equal(b[k]) for k in a)


def test_sft_has_one_bos_and_the_system_prompt(on_cpu, cpu_arguments, monkeypatch, tmp_path):
    import trl

    from src import sft_train

    seen = {}

    def train(self, *args, **kwargs):
        seen["ids"] = self.train_dataset[0]["input_ids"]
        seen["text"] = self.tokenizer.decode(seen["ids"])

    monkeypatch.setattr(trl.SFTTrainer, "train", train)
    sft_train.train_sft(argparse.Namespace(
        base_model=str(on_cpu / "base"), output_dir=str(tmp_path / "sft"), batch_size=1,
        gradient_accumulation_steps=1, learning_rate=2e-5, epochs=1, lora_r=4, lora_alpha=8,
        lora_dropout=0.0, local_path=str(on_cpu / "a.jsonl"), seed=42,
    ))
    assert seen["ids"][:2] == [TOKENS["bos"], TOKENS["start_of_turn"]]
    assert seen["ids"][-2:] == [TOKENS["end_of_turn"], TOKENS["newline"]]
    assert "GDPR compliance assistant" in seen["text"]


def test_dpo_starts_at_the_sft_reference_and_refuses_to_mix_runs(on_cpu, cpu_arguments, monkeypatch, tmp_path):
    import trl

    from src import dpo_train

    seen, real_train = {}, trl.DPOTrainer.train

    def train(self, *args, **kwargs):
        seen.update(self.train_dataset[0])
        return real_train(self, *args, **kwargs)

    monkeypatch.setattr(trl.DPOTrainer, "train", train)
    full = tmp_path / "full"
    dpo_train.train_dpo(dpo_args(on_cpu, full))

    # One <bos>; answers end as in SFT, then <eos>
    assert seen["prompt_input_ids"][:2] == [TOKENS["bos"], TOKENS["start_of_turn"]]
    for answer in ("chosen_input_ids", "rejected_input_ids"):
        assert seen[answer][-3:] == [TOKENS["end_of_turn"], TOKENS["newline"], TOKENS["eos"]]

    # With the SFT adapter as reference the first loss is ln 2; with Base it was 0.006 to 0.33
    first = next(x for x in history(full / "checkpoint-3") if "loss" in x)
    assert first["loss"] == pytest.approx(0.6931, abs=1e-3)
    assert first["rewards/chosen"] == pytest.approx(0, abs=1e-3)
    assert not same(weights(full), weights(on_cpu / "sft"))

    # An output folder is never continued silently, and only by the same run
    for changes in ({}, {"resume": True, "data": "b"}, {"resume": True, "beta": 0.3},
                    {"resume": True, "seed": 1}):
        with pytest.raises((SystemExit, ValueError, RuntimeError, FileExistsError)):
            dpo_train.train_dpo(dpo_args(on_cpu, full, **changes))

    # --stop_at ends early on the same trajectory
    short = tmp_path / "short"
    dpo_train.train_dpo(dpo_args(on_cpu, short, stop_at=3))
    assert same(weights(short / "checkpoint-3"), weights(full / "checkpoint-3"))
    assert not (short / "checkpoint-6").exists()

    # Another seed is another run
    other = tmp_path / "other"
    dpo_train.train_dpo(dpo_args(on_cpu, other, stop_at=3, seed=43))
    assert not same(weights(other / "checkpoint-3"), weights(full / "checkpoint-3"))
