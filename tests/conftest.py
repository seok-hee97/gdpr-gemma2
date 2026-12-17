"""Shared fixtures. Run with: pip install pytest && python -m pytest tests

The training tests run the real src.sft_train and src.dpo_train on a tiny random Gemma 2 on the
CPU. They need the gemma-2-2b-it tokenizer in models/gemma-2-2b-it (gated on Hugging Face) and are
skipped without it.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A folder with a tiny base model, an SFT adapter and two small DPO datasets."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Gemma2Config, Gemma2ForCausalLM

    from src import config

    if not os.path.exists(os.path.join(config.BASE_MODEL_PATH, "tokenizer_config.json")):
        pytest.skip("needs the gemma-2-2b-it tokenizer in models/gemma-2-2b-it")
    root = tmp_path_factory.mktemp("tiny")
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_PATH)
    tokenizer.save_pretrained(root / "base")
    torch.manual_seed(0)
    model = Gemma2ForCausalLM(Gemma2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, query_pre_attn_scalar=16,
    ))
    model.save_pretrained(root / "base")
    adapter = get_peft_model(
        model, LoraConfig(r=4, target_modules=config.TARGET_MODULES, task_type="CAUSAL_LM")
    )
    for name, param in adapter.named_parameters():
        if "lora_B" in name:  # zero by default; the adapter must differ from the base model
            torch.nn.init.normal_(param, std=0.3)
    adapter.save_pretrained(root / "sft")

    rows = [{"instruction": f"Question {i} about the GDPR?", "input": "", "output": f"Article {i} applies.",
             "rejected": f"Article {i + 40} applies, and nothing else."} for i in range(1, 31)]
    for name, data in (("a", rows), ("b", rows[::-1])):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    return root


@pytest.fixture
def on_cpu(tiny, monkeypatch):
    """Point src.config at the tiny model on the CPU."""
    import torch

    from src import config

    for name, value in {
        "DEVICE": "cpu", "TORCH_DTYPE": torch.float32, "USE_QUANTIZATION": False,
        "ensure_base_model": lambda: None, "BASE_MODEL_PATH": str(tiny / "base"),
        "MAX_LENGTH": 256, "MAX_PROMPT_LENGTH": 128,
    }.items():
        monkeypatch.setattr(config, name, value)
    return tiny
