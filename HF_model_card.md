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
      value: 0.1684
    - type: bleu
      name: BLEU
      value: 0.0756
    - type: bertscore
      name: BERTScore F1
      value: 0.8373
    - type: llm_judge
      name: Legal Correctness (GPT-4o, 1-5)
      value: 2.25
    - type: llm_judge
      name: Article Accuracy (GPT-4o, 1-5)
      value: 1.75
    - type: llm_judge
      name: Compliance Alignment (GPT-4o, 1-5)
      value: 2.51
    - type: llm_judge
      name: Clarity (GPT-4o, 1-5)
      value: 2.60
---

# GDPR-Gemma-2-2B — GDPR Q&A (Research Artefact)

A fine-tune of **`google/gemma-2-2b-it`** for English GDPR (General Data
Protection Regulation) Q&A, trained in three stages: Supervised Fine-Tuning,
Dynamic Rejection sampling, and Direct Preference Optimization (DPO), using
QLoRA.

> **Worse than the base model.** On 63 held-out GDPR questions this model
> scores below `gemma-2-2b-it` on every answer-quality criterion, and in more
> than half of its answers it repeats a phrase until the length limit. It is
> released to document the training pipeline; for GDPR questions, use the base
> model instead.
>
> The training had known problems, listed under [Known issues](#known-issues).
> Later models were retrained without them, and one scores above the base
> model on two of four criteria; they are described in the
> [GitHub README](https://github.com/seok-hee97/gdpr-gemma2#evaluation-results).
> The weights published here are still the original ones.

> **Disclaimer**: This model provides informational guidance only and **does
> not constitute legal advice**. Always consult a qualified legal
> professional for binding GDPR compliance decisions.

- 🔗 GitHub: <https://github.com/seok-hee97/gdpr-gemma2>
- 🧑‍💻 Author: **seok-hee97** (HF: `cycloevan`)
- 🏷️ Base: `google/gemma-2-2b-it`
- 🌐 Language: English

---

## Training Pipeline (3-Stage)

```
                ┌──────────────┐     ┌────────────────────┐     ┌──────────────┐
 Base Gemma-2 ─►│ Stage 1: SFT │ ──► │ Stage 2: Dynamic   │ ──► │ Stage 3: DPO │
                │  (knowledge) │     │ Rejection Sampling │     │ (alignment)  │
                └──────────────┘     └────────────────────┘     └──────────────┘
```

| Stage | Goal | Method |
|---|---|---|
| 1. SFT | Inject GDPR domain knowledge | QLoRA SFT on expert Q&A |
| 2. Dynamic Rejection | Build preference pairs | Sample SFT outputs (T=0.9, max 256 tokens) as `rejected`; dataset answer = `chosen` |
| 3. DPO | Align preferences toward the dataset answers | DPO on top of the SFT adapter (β=0.1) |

---

## Training Configuration

| Component | Value |
|---|---|
| Base model | `google/gemma-2-2b-it` |
| Quantization | 4-bit NF4 (QLoRA), bf16 compute |
| LoRA `r` / `alpha` / `dropout` | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| SFT epochs / LR | 3 / 2e-5 |
| DPO epochs / LR / β | 3 / 5e-6 / 0.1 |
| Batch size / Grad accum | 1 / 4 |
| Max prompt / total length | 1024 / 2048 |
| Optimizer | `paged_adamw_8bit` |
| Hardware | NVIDIA DGX Spark (CUDA, bf16) |

---

## Evaluation

63 questions from
[`sims2k/GDPR_QA_instruct_eval_dataset`](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_eval_dataset),
none of which are in the training data. Up to 1,536 new tokens, temperature
0.1, top_p 0.2, one `<bos>` token. Every answer was scored by GPT-4o
(`gpt-4o-2024-08-06`, temperature 0, 1–5 scale). The models were evaluated as
LoRA adapters on the 4-bit base model; the weights published here are the same
adapter merged into the bf16 base.

### Answer quality (GPT-4o judge, 1–5, n=63)

| Criterion             | Base     | SFT  | **DPO (this model)** |
|-----------------------|----------|------|----------------------|
| Legal Correctness     | **2.98** | 2.70 | 2.25                 |
| Article Accuracy      | **2.45** | 2.15 | 1.75                 |
| Compliance Alignment  | **3.54** | 3.02 | 2.51                 |
| Clarity               | **4.16** | 3.59 | 2.60                 |

This model scores below Base on all four criteria (paired permutation test,
p < 0.001 for each). The SFT model it was built on also scores below Base on
all four (p ≤ 0.03).

### Automatic metrics and answer behaviour (n=63)

| | Base | SFT | **DPO (this model)** |
|---|---|---|---|
| ROUGE-L | 0.190 | 0.207 | 0.168 |
| BLEU | 0.093 | 0.131 | 0.076 |
| BERTScore F1 | 0.847 | 0.849 | 0.837 |
| Answers cut off at 1,536 tokens | 3 | 9 | 41 |
| Answers that repeat themselves | 4 | 14 | 37 |
| Answers citing an article number above 99 | 0 | 1 | 14 |

An answer "repeats itself" when some 6-word sequence occurs 10 or more times.
The GDPR has 99 articles, so a higher number is invented.

### What the evaluation shows

- **This model is worse than Base on unseen GDPR questions.** The most visible
  failure is repetition: in 37 of 63 answers it repeats a phrase until the
  token limit, often with rising or invented article numbers ("Article
  82(133), Article 82(134), …").
- **Its answers that do not repeat are closer to Base**, but still score lower
  on the questions we can compare.
- An earlier evaluation of this model on questions from its training data,
  with answers cut at 512 tokens, found it close to Base. That evaluation
  favoured the fine-tuned models and is superseded.

### Known issues

1. **The DPO reference was the base model instead of the SFT model.** The DPO
   loss was therefore already near zero (0.006) at the first logged step.
2. **Rejected answers were cut at 256 tokens** (278 of 316 reached the limit),
   so length alone often separates chosen from rejected answers.
3. **Every training prompt started with two `<bos>` tokens**, because the chat
   template and the tokenizer each added one.
4. **The training prompt differs from the one used here.** Training sent the
   bare question; the evaluation (and the Quickstart below) send the system
   prompt, then `Question: …`. Evaluated again in its training format (two
   `<bos>`, bare question), this model scores about the same (2.37 / 1.68 /
   2.67 / 2.79, against 2.25 / 1.75 / 2.51 / 2.60) and is still below Base on
   all four criteria, so the difference in format does not explain the gap.

The training code has been fixed for all four. These weights come from before
the fixes. The
[GitHub README](https://github.com/seok-hee97/gdpr-gemma2#evaluation-results)
has the full comparison, including the retrained models, and the list of issues.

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

SYSTEM = (
    "You are a professional GDPR compliance assistant. "
    "Provide accurate, legal, and clear guidance based on the General Data "
    "Protection Regulation."
)

def ask_gdpr(question: str, max_new_tokens: int = 512) -> str:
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

---

## Intended Use

- **In-scope**: Educational explanations of GDPR articles and principles,
  drafting first-pass compliance summaries, internal training material,
  GDPR-aware chatbot prototypes.
- **Out-of-scope**: Binding legal opinions, jurisdiction-specific advice
  outside the EU/EEA, regulated decisions affecting individuals' rights,
  enforcement/litigation strategy.

## Limitations & Risks

- **Worse than Base**: see [Evaluation](#evaluation). Do not deploy this
  model where the base model is available.
- **Repetition**: more than half of its answers repeat a phrase until the
  length limit.
- **Snapshot of the regulation**: Trained on a static GDPR Q&A dataset;
  does not reflect post-training case law (CJEU rulings, EDPB guidelines)
  or national supervisory authority decisions.
- **English only**: No multilingual coverage; legal language outside English
  may degrade significantly.
- **Article-citation accuracy**: Average 1.75/5 (Base 2.45/5). In 14 of 63
  held-out answers the model cites article numbers that do not exist in the
  GDPR. Always verify citations against the official GDPR text.
- **Flawed DPO stage**: trained on 316 self-generated preference pairs with the
  wrong reference model and truncated rejections (see
  [Known issues](#known-issues)).
- **Hallucination**: As with any LLM, it can fabricate plausible-looking
  legal references. Treat outputs as drafts, not authoritative sources.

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
  title  = {GDPR-Gemma-2-2B: A 3-Stage Fine-Tune of Gemma 2 for GDPR Q&A
            (Research Artefact)},
  author = {seok-hee97},
  year   = {2026},
  howpublished = {Hugging Face Model Hub},
  url    = {https://huggingface.co/cycloevan/gdpr_gemma-2-2b},
  note   = {Scores below the base model gemma-2-2b-it on held-out
            questions. See the model card for known issues.}
}
```
