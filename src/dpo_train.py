import argparse
import functools
import hashlib
import json
import os
import torch

# PyTorch 2.6 changed torch.load default to weights_only=True, which breaks
# transformers<4.46 checkpoint resume (rng_state.pth contains numpy globals).
# Force weights_only=False for all torch.load calls in this process.
_orig_torch_load = torch.load
def _compat_torch_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(f, *args, **kwargs)
torch.load = _compat_torch_load

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    TrainerCallback,
    set_seed
)
from peft import PeftModel
from trl import DPOTrainer
from datasets import load_dataset
from . import config
from .prompts import question_text, user_message

# Gemma 2's chat template closes the model turn with this, and SFT learns to emit it
ANSWER_END = "<end_of_turn>\n"

REFERENCE_ADAPTER = "reference"
RUN_CONFIG_NAME = "run_config.json"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_run_config(args):
    """Everything that must be unchanged for a resumed run to be the same run."""
    return {
        "dataset_sha256": _sha256(args.dataset_path),
        "sft_adapter_sha256": _sha256(
            os.path.join(args.sft_model_path, "adapter_model.safetensors")
        ),
        "dpo_reference": "sft_adapter",
        "beta": args.beta,
        "loss_type": args.loss_type,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "exclude_sha256": _sha256(args.exclude_path) if args.exclude_path else None,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_prompt_length": config.MAX_PROMPT_LENGTH,
        "max_length": config.MAX_LENGTH,
        "prompt_bos": "single",
        "prompt_format": "system",
        "answer_end": ANSWER_END,
    }


def prepare_output_dir(args):
    """Validate output_dir before any model is loaded. Returns True when resuming.

    Checkpoints are never picked up implicitly: an earlier run was silently
    continued on a regenerated dataset because its output_dir was reused.
    """
    has_checkpoint = os.path.isdir(args.output_dir) and any(
        d.startswith("checkpoint-") for d in os.listdir(args.output_dir)
    )
    run_config = _build_run_config(args)
    run_config_path = os.path.join(args.output_dir, RUN_CONFIG_NAME)

    if not args.resume:
        if has_checkpoint:
            raise FileExistsError(
                f"{args.output_dir} already contains checkpoints. Pass --resume to "
                f"continue that run, or use a new --output_dir."
            )
        os.makedirs(args.output_dir, exist_ok=True)
        with open(run_config_path, "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)
        return False

    if not has_checkpoint:
        raise FileNotFoundError(f"--resume given, but no checkpoint in {args.output_dir}.")
    if not os.path.isfile(run_config_path):
        raise FileNotFoundError(
            f"{run_config_path} is missing, so the checkpoint cannot be matched to this "
            f"dataset and these settings. Start over with a new --output_dir."
        )
    with open(run_config_path, encoding="utf-8") as f:
        saved = json.load(f)
    changed = sorted(
        k for k in saved.keys() | run_config.keys() if saved.get(k) != run_config.get(k)
    )
    if changed:
        raise ValueError(
            "Cannot resume: these differ from the original run: " + ", ".join(changed)
        )
    return True


class StopAt(TrainerCallback):
    """End training early but keep the learning-rate schedule of the full run."""

    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_training_stop = True


def exclude_questions(dataset, path):
    """Remove the pairs whose question or chosen answer is in the JSONL file at path."""
    def question(ex):
        return " ".join(question_text(ex["instruction"], ex.get("input")).split())

    with open(path, encoding="utf-8") as f:
        kept_aside = [json.loads(line) for line in f if line.strip()]
    questions = {question(ex) for ex in kept_aside}
    answers = {" ".join(ex["output"].split()) for ex in kept_aside}
    return dataset.filter(
        lambda ex: question(ex) not in questions and " ".join(ex["output"].split()) not in answers
    )


def train_dpo(args):
    resume = prepare_output_dir(args)
    set_seed(args.seed)
    config.ensure_base_model()

    # 1. Load Tokenizer (SFT 단계에서 사용된 것과 동일하게)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Dynamic Dataset
    print(f"Loading dynamic dataset from {args.dataset_path}")
    dataset = load_dataset("json", data_files=args.dataset_path, split="train")

    # Pairs whose rejected answer equals the chosen one carry no preference signal
    before = len(dataset)
    dataset = dataset.filter(lambda ex: ex["output"].split() != ex["rejected"].split())
    if len(dataset) < before:
        print(f"Dropped {before - len(dataset)} pairs where rejected equals chosen.")

    # Questions kept aside for choosing a checkpoint (dev_check.py) must not be trained on
    if args.exclude_path:
        before = len(dataset)
        dataset = exclude_questions(dataset, args.exclude_path)
        print(f"Dropped {before - len(dataset)} pairs that are in {args.exclude_path}.")

    def format_dpo(example):
        # Same user message as in SFT, rejection generation and inference (prompts.py)
        content = user_message(question_text(example['instruction'], example.get('input')))
        messages = [{"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # TRL 0.8.6 prepends bos_token_id itself; drop the template's <bos> so there is one
        if tokenizer.bos_token and prompt.startswith(tokenizer.bos_token):
            prompt = prompt[len(tokenizer.bos_token):]
        # End each answer as SFT and the chat template do; TRL 0.8.6 then appends <eos>
        return {
            "prompt": prompt,
            "chosen": example['output'] + ANSWER_END,
            "rejected": example['rejected'] + ANSWER_END,
        }
    
    dataset = dataset.map(format_dpo, remove_columns=dataset.column_names)
    
    # Validation Split (seed 고정 — resume 시 동일 분할 보장)
    dataset_split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset_split["train"]
    eval_dataset = dataset_split["test"]

    # 3. Model Configuration
    # Force single-GPU placement (same rationale as sft_train.py)
    load_kwargs = {
        "torch_dtype": config.TORCH_DTYPE,
        "device_map": {"": 0} if config.DEVICE == "cuda" else "auto",
    }
    if config.USE_QUANTIZATION:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=config.TORCH_DTYPE,
            llm_int8_enable_fp32_cpu_offload=False,
        )
        load_kwargs["quantization_config"] = bnb_config

    # Base Model 로드 (Gemma2: sliding window + softmax capping 호환을 위해 eager 사용)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, attn_implementation="eager", **load_kwargs
    )

    # [중요] Stage 1에서 학습한 SFT 어댑터를 먼저 로드
    print(f"Loading SFT adapter from {args.sft_model_path} as a starting point for DPO...")
    model = PeftModel.from_pretrained(base_model, args.sft_model_path, is_trainable=True)

    # DPO reference = frozen copy of the SFT adapter. Without a reference adapter,
    # TRL disables all adapters for the reference pass, i.e. it uses the *Base* model.
    # Sanity check: the first logged loss should be ~0.69 (sigmoid), rewards/* ~0.
    model.load_adapter(args.sft_model_path, adapter_name=REFERENCE_ADAPTER, is_trainable=False)
    model.set_adapter("default")
    # Save only the trained adapter. If the reference were saved too, the HF Trainer
    # would resume from that subfolder and leave "default" at its SFT weights.
    model.save_pretrained = functools.partial(
        model.save_pretrained, selected_adapters=["default"]
    )

    # [필수] Gradient checkpointing 호환 설정
    model.config.use_cache = False              # use_cache와 gradient checkpointing은 충돌
    model.enable_input_require_grads()           # quantized + PEFT 모델에서 gradient checkpointing 작동에 필수

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_pin_memory=False,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit or None,
        evaluation_strategy="steps",
        eval_steps=args.save_steps,
        logging_steps=5,
        warmup_ratio=0.1,  # DPO 권장: 학습 초기 안정화
        bf16=(config.DEVICE == "cuda"),
        fp16=False,
        remove_unused_columns=False,
        report_to="none",
        # Load best model (by eval_loss) to avoid overfit last-epoch
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="paged_adamw_8bit",  # QLoRA 표준: optimizer state 메모리 75% 절감
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # PEFT 호환
        max_grad_norm=1.0,  # Gradient clipping (DPO 안정성)
        seed=args.seed,
    )

    # 5. DPO Trainer (SFT PEFT 모델이 이미 로드되어 있으므로 peft_config 불필요)
    #    loss_type="ipo" — more robust to noisy preference pairs than the
    #    default sigmoid loss (see config.DPO_LOSS_TYPE for rationale).
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        beta=args.beta,
        loss_type=args.loss_type,
        model_adapter_name="default",
        ref_adapter_name=REFERENCE_ADAPTER,
        max_prompt_length=config.MAX_PROMPT_LENGTH,
        max_length=config.MAX_LENGTH,
        callbacks=[StopAt(args.stop_at)] if args.stop_at else None,
    )

    print(f"Starting Stage 3: DPO Alignment with {len(train_dataset)} train and {len(eval_dataset)} eval samples...")
    trainer.train(resume_from_checkpoint=resume)

    print(f"Saving final DPO model to {args.output_dir}...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("DPO Training Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Direct Preference Optimization (DPO)")
    parser.add_argument("--base_model", type=str, default=config.BASE_MODEL_PATH)
    parser.add_argument("--sft_model_path", type=str, default=config.SFT_MODEL_PATH)
    parser.add_argument("--dataset_path", type=str, default=config.DYNAMIC_DATASET_PATH)
    parser.add_argument("--output_dir", type=str, default=config.DPO_MODEL_PATH)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--learning_rate", type=float, default=config.DPO_LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=config.DPO_EPOCHS)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Stop after this many optimizer steps (overrides --epochs)")
    parser.add_argument("--stop_at", type=int, default=None,
                        help="End at this step (a multiple of --save_steps) with the learning-rate "
                             "schedule of --max_steps or --epochs")
    parser.add_argument("--save_steps", type=int, default=100, help="Save and evaluate every N steps")
    parser.add_argument("--save_total_limit", type=int, default=3,
                        help="Checkpoints to keep; 0 keeps all, to choose one with src.dev_check")
    parser.add_argument("--exclude_path", type=str, default=None,
                        help="JSONL with questions to leave out of training and validation")
    parser.add_argument("--beta", type=float, default=config.DPO_BETA)
    parser.add_argument("--seed", type=int, default=42,
                        help="Training randomness (dropout, data order); the 90/10 split is fixed")
    parser.add_argument(
        "--loss_type",
        type=str,
        default=config.DPO_LOSS_TYPE,
        choices=["sigmoid", "ipo", "hinge", "kto_pair"],
        help="DPO loss variant (default from config.DPO_LOSS_TYPE — currently 'sigmoid').",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the last checkpoint in --output_dir. Refused if the dataset, "
             "SFT adapter or hyperparameters differ from the original run.",
    )
    args = parser.parse_args()
    train_dpo(args)
