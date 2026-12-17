from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from peft import PeftModel
from . import config
from .prompts import SYSTEM_PROMPT, user_message  # noqa: F401  (SYSTEM_PROMPT kept for importers)
import os


def resolve_model_path(model_path):
    """Map the "final", "base", "sft" and "dpo" shortcuts to their paths; return anything else
    unchanged. "final" is the published adapter and is downloaded when it is not here."""
    if model_path == "final":
        return config.final_adapter_path()
    return {
        "base": config.BASE_MODEL_PATH,
        "sft": config.SFT_MODEL_PATH,
        "dpo": config.DPO_MODEL_PATH,
    }.get(model_path, model_path)


class GDPRInference:
    def __init__(self, model_path="final", prompt_bos="single", prompt_format="system"):
        """
        model_path: "final"(공개한 최종 모델), "base", "sft", "dpo" 중 선택하거나 특정 경로 입력
        prompt_bos: "single" (correct) or "double", the "<bos><bos>" prompts the models
            trained before 2026-12-16 saw; generate_with_stats() only, for comparison runs
        prompt_format: see prompts.user_message(); "question" only for comparison runs
        """
        if prompt_bos not in ("single", "double"):
            raise ValueError(f"prompt_bos must be 'single' or 'double', not {prompt_bos!r}")
        user_message("", prompt_format)  # validate
        self.model_name = resolve_model_path(model_path)
        self.prompt_bos = prompt_bos
        self.prompt_format = prompt_format

        print(f"Initializing Inference Engine for path: {self.model_name}")
        config.ensure_base_model()

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_PATH)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model (하드웨어 자동 감지 + Gemma2 최적화)
        load_kwargs = {
            "torch_dtype": config.TORCH_DTYPE,
            # "auto" puts part of the model on disk when memory is short, and PEFT 0.11.1 then
            # fails to load the adapter (KeyError: '...embed_tokens'). Off CUDA, keep it in one place.
            "device_map": "auto" if config.DEVICE == "cuda" else {"": config.DEVICE},
            "low_cpu_mem_usage": True,
            "attn_implementation": "eager",  # Gemma2 sliding window 호환
        }
        if config.USE_QUANTIZATION:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=config.TORCH_DTYPE,
            )
        base_model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_PATH, **load_kwargs
        )

        # Check if it's an adapter path (SFT/DPO outputs are adapters by default in our scripts)
        # 경로 비교는 realpath로 정규화 (상대경로 vs 절대경로 불일치 방지)
        adapter_path = os.path.join(self.model_name, "adapter_config.json")
        is_base_model = os.path.realpath(self.model_name) == os.path.realpath(config.BASE_MODEL_PATH)

        if is_base_model:
            print(f"Using Base Model (already loaded): {self.model_name}")
            self.model = base_model
        elif os.path.exists(adapter_path):
            print(f"Loading Adapter from: {self.model_name}")
            self.model = PeftModel.from_pretrained(base_model, self.model_name)
        else:
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {self.model_name}\n해당 단계의 학습을 먼저 완료해 주세요.")
        
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=512,
        )

    def format_prompt(self, prompt):
        messages = [{"role": "user", "content": user_message(prompt, self.prompt_format)}]
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False
        )

    def reset_cache(self):
        """Drop the generation cache that transformers keeps between calls. Gemma 2's cache only
        grows, so its size depends on the earlier prompts; a different size changes the rounding
        and can change a sampled answer even with the same seed."""
        model = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        if hasattr(model, "_cache"):
            del model._cache

    def generate_with_stats(self, prompt, max_new_tokens=512, temperature=0.1, top_p=0.2):
        """Same generation as generate(), plus the number of new tokens and whether
        the answer was cut off at max_new_tokens."""
        formatted_prompt = self.format_prompt(prompt)
        # The chat template already starts with <bos>; adding special tokens gives a second one
        add_special = self.prompt_bos == "double"
        outputs = self.pipe(
            formatted_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            truncation=True,
            pad_token_id=self.tokenizer.eos_token_id,
            add_special_tokens=add_special,
            return_tensors=True,
        )
        prompt_ids = self.tokenizer(formatted_prompt, add_special_tokens=add_special)["input_ids"]
        all_ids = [int(t) for t in outputs[0]["generated_token_ids"]]
        if all_ids[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError("Generated sequence does not start with the prompt tokens")
        new_ids = all_ids[len(prompt_ids):]
        stopped = bool(new_ids) and new_ids[-1] in self._stop_token_ids()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return {
            "text": text,
            "new_tokens": len(new_ids),
            "hit_limit": len(new_ids) >= max_new_tokens and not stopped,
        }

    def _stop_token_ids(self):
        ids = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<end_of_turn>")}
        eos = self.model.generation_config.eos_token_id
        ids.update(eos if isinstance(eos, (list, tuple)) else [eos])
        ids.discard(None)
        return ids

    def generate(self, prompt, max_new_tokens=512, temperature=0.1, top_p=0.2):
        formatted_prompt = self.format_prompt(prompt)

        outputs = self.pipe(
            formatted_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            truncation=True,
            pad_token_id=self.tokenizer.eos_token_id,
            add_special_tokens=False,  # the chat template already starts with <bos>
        )
        
        # Extract response after the last turn
        generated_text = outputs[0]["generated_text"]
        if "<start_of_turn>model\n" in generated_text:
            return generated_text.split("<start_of_turn>model\n")[-1].strip()
        return generated_text.strip()

if __name__ == "__main__":
    # 간단한 테스트 실행
    print("Loading the final model for test...")
    infer = GDPRInference()
    question = "What is the legal basis for processing data in clinical trials?"
    print(f"\nQuestion: {question}")
    print(f"Answer: {infer.generate(question, max_new_tokens=1536)}")
