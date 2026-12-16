---
library_name: transformers
license: gemma
language:
- en
pipeline_tag: text-generation
base_model: google/gemma-2-2b-it
tags:
- gemma
- gemma-2
- gdpr
- compliance
- legal
- dpo
- qlora
- sft
datasets:
- sims2k/GDPR_QA_instruct_dataset
- cycloevan/gdpr-sft-2277-combined
- cycloevan/gdpr-dpo-2277-targeted
model-index:
- name: gdpr_gemma-2-2b
  results:
  - task:
      type: text-generation
      name: GDPR Q&A
    dataset:
      type: sims2k/GDPR_QA_instruct_eval_dataset
      name: GDPR_QA_instruct_eval_dataset (held out, 63 questions)
      split: train
    metrics:
    - type: rouge
      name: ROUGE-L
      value: 0.1830
    - type: bleu
      name: BLEU
      value: 0.1281
    - type: bertscore
      name: BERTScore F1
      value: 0.8540
    - type: llm_judge
      name: Legal Correctness (GPT-4o, 1-5)
      value: 3.19
    - type: llm_judge
      name: Article Accuracy (GPT-4o, 1-5)
      value: 3.03
    - type: llm_judge
      name: Compliance Alignment (GPT-4o, 1-5)
      value: 3.67
    - type: llm_judge
      name: Clarity (GPT-4o, 1-5)
      value: 4.17
---

# GDPR-Gemma-2-2B — GDPR Q&A (Research Model)

A fine-tune of **`google/gemma-2-2b-it`** for English questions about the GDPR
(General Data Protection Regulation). It was trained with QLoRA in two steps:
supervised fine-tuning (SFT) on GDPR question–answer pairs, then a short Direct
Preference Optimization (DPO) against wrong answers written by another model.

> **What to expect.** On 63 held-out GDPR questions scored by GPT-4o, this model
> scores above `gemma-2-2b-it` on Article Accuracy and Legal Correctness, and
> level with it on Compliance Alignment and Clarity. The gain is modest, and it
> was measured on one training run. The gain in Legal Correctness comes mainly
> from questions that begin with an instruction text also used in training; on
> the others it is not significant. **Its article citations are often wrong**
> (3.03 out of 5): check each one against the regulation.

> **The model changed on 2026-12-16.** Earlier downloads contain a different
> model (DPO v1), which scores well below the base model. The claim on its card
> that it improved on the base model was wrong: it came from 10 questions that
> were part of the training data. That version is kept under the tag
> [`dpo-v1`](https://huggingface.co/cycloevan/gdpr_gemma-2-2b/tree/dpo-v1).

> **Disclaimer**: This model provides informational guidance only and **does
> not constitute legal advice**. Always consult a qualified legal
> professional for binding GDPR compliance decisions.

- 🔗 GitHub: <https://github.com/seok-hee97/gdpr-gemma2>
- 🧑‍💻 Author: **seok-hee97** (HF: `cycloevan`)
- 🏷️ Base: `google/gemma-2-2b-it`
- 🌐 Language: English

---

## Evaluation

63 questions from
[`sims2k/GDPR_QA_instruct_eval_dataset`](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_eval_dataset),
none of which are in the training data, although 20 begin with an instruction
text that is (see below). Up to 1,536 new tokens, temperature
0.1, top_p 0.2. Every answer was scored by GPT-4o (`gpt-4o-2024-08-06`,
temperature 0, 1–5 scale). The models were evaluated as LoRA adapters on the
4-bit base model. The weights published here are the same adapter merged into
the bf16 base; the merged model itself was not scored. The scored adapter is in
[`adapters/dpo-v3b-external`](#adapters), and every answer and score is in
[`cycloevan/gdpr-gemma2-heldout-eval`](https://huggingface.co/datasets/cycloevan/gdpr-gemma2-heldout-eval).

### Answer quality (GPT-4o judge, 1–5, n=63)

| Criterion | Base | SFT only | **This model** | Difference from Base | Previous version (DPO v1) |
|---|---|---|---|---|---|
| Legal Correctness | 2.98 | 2.81 | **3.19** | +0.21 (p = 0.01) | 2.25 |
| Article Accuracy | 2.45 | 2.56 | **3.03** | +0.58 (p < 0.001) | 1.75 |
| Compliance Alignment | 3.54 | 3.16 | **3.67** | +0.13 (p = 0.23) | 2.51 |
| Clarity | 4.16 | 3.54 | **4.17** | +0.02 (p = 1.0) | 2.60 |

p values are from a paired permutation test. The first two differences remain
significant after Holm correction over the four criteria (p = 0.03 and
p < 0.001). "SFT only" is the model this one was trained from.

### Automatic metrics and answer behaviour (n=63)

| | Base | SFT only | **This model** | Previous version (DPO v1) |
|---|---|---|---|---|
| ROUGE-L | 0.190 | 0.207 | 0.183 | 0.168 |
| BLEU | 0.093 | 0.138 | 0.128 | 0.076 |
| BERTScore F1 | 0.847 | 0.850 | 0.854 | 0.837 |
| Mean new tokens | 938 | 672 | 569 | 1,176 |
| Answers cut off at 1,536 tokens | 3 | 7 | 0 | 41 |
| Answers that repeat themselves | 4 | 14 | 0 | 37 |
| Answers citing at least one article | 50 | 56 | 61 | 53 |
| Cited articles also in the reference (precision) | 0.40 | 0.55 | 0.35 | 0.44 |
| Reference articles also cited (recall) | 0.32 | 0.32 | 0.44 | 0.34 |

An answer "repeats itself" when some 6-word sequence occurs 10 or more times.

### How far to trust these numbers

- **The Legal Correctness gain may not carry over to other kinds of questions.**
  20 of the 63 questions begin with the same "Create a detailed step-by-step
  guide…" text as 44 training pairs. On those, the difference from Base is +0.45
  (p = 0.003); on the other 43 it is +0.09 (p = 0.43). Article Accuracy rises in
  both groups: +0.60 (p = 0.002) and +0.57 (p < 0.001). The split was made after
  the results were known, so treat it as a caution.
- **One run.** The model was trained once and answered each question once, with
  one judge and one set of reference answers. Whether the same training gives
  the same gain again has not been tested.
- **Part of the Article Accuracy gain comes from citing more often.** The rubric
  gives the lowest score to an answer that cites nothing where an article is
  relevant. The share of this model's citations that match the reference is not
  higher than for Base.
- **It can be confidently wrong.** Asked about the dispute resolution procedure
  in Article 65(1)(a), it described an internal company process; that article is
  about binding decisions of the European Data Protection Board.

The [GitHub README](https://github.com/seok-hee97/gdpr-gemma2#evaluation-results)
compares all the models of this project and explains how the checkpoint was chosen.

---

## Training

| Step | Data | Method |
|---|---|---|
| 1. SFT | [2,277 question–answer pairs](https://huggingface.co/datasets/cycloevan/gdpr-sft-2277-combined): 316 from `sims2k/GDPR_QA_instruct_dataset`, 1,961 generated with Upstage Solar | QLoRA, 3 epochs |
| 2. DPO | [Targeted rejections](https://huggingface.co/datasets/cycloevan/gdpr-dpo-2277-targeted) written by GPT-4o-mini: near copies of the good answers with a wrong article, principle or scope | 30 steps (120 of 1,986 training pairs), with the SFT model as the reference |

| Component | Value |
|---|---|
| Quantization | 4-bit NF4 (QLoRA), bf16 compute |
| LoRA `r` / `alpha` / `dropout` | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Learning rate, SFT / DPO | 2e-5 / 5e-6 |
| DPO loss / β | sigmoid / 0.1 |
| Batch size / gradient accumulation | 1 / 4 |
| Max prompt / total length | 1024 / 2048 |
| Optimizer | `paged_adamw_8bit` |
| Hardware | 1 × NVIDIA RTX 3090 |

DPO was stopped early on purpose. On 64 development questions, answer quality
peaked around step 30 and was below the SFT model by step 100. DPO with
rejections generated by the SFT model itself, instead of an external model, gave
a model below Base on all four criteria.

---

## Quickstart

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "cycloevan/gdpr_gemma-2-2b"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="eager",  # recommended for Gemma-2
)

# The model was trained with this exact prompt format
SYSTEM = (
    "You are a professional GDPR compliance assistant. "
    "Provide accurate, legal, and clear guidance based on the General Data "
    "Protection Regulation."
)

def ask_gdpr(question: str, max_new_tokens: int = 1024) -> str:
    messages = [{"role": "user", "content": f"{SYSTEM}\n\nQuestion: {question}"}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # The chat template already starts with <bos>; do not add a second one.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.1,
        top_p=0.2,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

print(ask_gdpr("What are the main principles of GDPR?"))
```

### Adapters

The repository root holds the merged model. The LoRA adapters are in `adapters/`:

| Folder | Content |
|---|---|
| `adapters/dpo-v3b-external` | The adapter that was evaluated, before merging |
| `adapters/sft-v2b` | The SFT model that DPO started from ("SFT only" in the tables) |

To load an adapter as in the evaluation (4-bit, needs `peft`, `bitsandbytes` and a CUDA GPU):

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

base = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b-it",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
    attn_implementation="eager",
)
model = PeftModel.from_pretrained(
    base, "cycloevan/gdpr_gemma-2-2b", subfolder="adapters/dpo-v3b-external"
)
```

---

## Intended Use

- **In-scope**: Educational explanations of GDPR articles and principles,
  drafting first-pass compliance summaries, internal training material,
  GDPR-aware chatbot prototypes.
- **Out-of-scope**: Binding legal opinions, jurisdiction-specific advice
  outside the EU/EEA, regulated decisions affecting individuals' rights,
  enforcement/litigation strategy.

## Limitations & Risks

- **Article citations**: average 3.03/5 (Base 2.45/5). Always verify citations
  against the official GDPR text.
- **Hallucination**: As with any LLM, it can fabricate plausible-looking
  legal references. Treat outputs as drafts, not authoritative sources.
- **Snapshot of the regulation**: Trained on a static GDPR Q&A dataset;
  does not reflect post-training case law (CJEU rulings, EDPB guidelines)
  or national supervisory authority decisions.
- **Mostly synthetic training data**: 1,961 of the 2,277 SFT pairs and all DPO
  rejections were written by other language models, so they can contain legal
  errors.
- **English only**: No multilingual coverage; legal language outside English
  may degrade significantly.

## Ethical Considerations

GDPR compliance affects individuals' fundamental rights to privacy and data
protection. Errors in legal interpretation may cause organisations to
mishandle personal data or mislead data subjects. Use only as a
decision-support tool, never as the sole basis for compliance actions.

## License

This model is a modified version of `google/gemma-2-2b-it`: it was fine-tuned and
the resulting adapter was merged into the base weights.

Gemma is provided under and subject to the Gemma Terms of Use found at
[gemma.ai/resources/terms](https://gemma.ai/resources/terms). A copy is included
in this repository as `GEMMA_TERMS_OF_USE.md`, together with a `NOTICE` file.
By using or redistributing this model you agree to those terms, including the use
restrictions in Section 3.2 and the
[Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy).

## Citation

```bibtex
@misc{gdpr_gemma_2_2b_2026,
  title  = {GDPR-Gemma-2-2B: Fine-Tuning Gemma 2 for GDPR Q&A with SFT and DPO},
  author = {seok-hee97},
  year   = {2026},
  howpublished = {Hugging Face Model Hub},
  url    = {https://huggingface.co/cycloevan/gdpr_gemma-2-2b},
  note   = {Research model. Version of 2026-12-16 (DPO v3b-external); the
            previous version is tagged dpo-v1.}
}
```
