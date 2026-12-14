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
      type: sims2k/GDPR_QA_instruct_dataset
      name: GDPR_QA_instruct_dataset (training split, not held out)
      split: train[:100]
    metrics:
    - type: rouge
      name: ROUGE-L
      value: 0.2252
    - type: bleu
      name: BLEU
      value: 0.1034
    - type: bertscore
      name: BertScore F1
      value: 0.8527
    - type: llm_judge
      name: Legal Correctness (GPT-4o, n=50)
      value: 3.06
    - type: llm_judge
      name: Article Accuracy (GPT-4o, n=50)
      value: 2.50
    - type: llm_judge
      name: Compliance Alignment (GPT-4o, n=50)
      value: 3.40
    - type: llm_judge
      name: Clarity (GPT-4o, n=50)
      value: 3.74
---

# GDPR-Gemma-2-2B — GDPR Q&A (Research Artefact)

A fine-tune of **`google/gemma-2-2b-it`** for English GDPR (General Data
Protection Regulation) Q&A, trained in three stages: Supervised Fine-Tuning,
Dynamic Rejection sampling, and Direct Preference Optimization (DPO), using
QLoRA.

> **Not better than the base model.** In our evaluation this model did not
> outperform `gemma-2-2b-it` on any answer-quality criterion. It is released to
> document the training pipeline; for GDPR questions, use the base model
> instead.
>
> **The results are preliminary.** The evaluation and the DPO stage both have
> known problems, listed under [Known issues](#known-issues).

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

Quantitative metrics on 100 samples from `sims2k/GDPR_QA_instruct_dataset`;
answer quality scored by GPT-4o on 50 of them (1–5 scale). An earlier n=10
evaluation suggested DPO exceeded Base; that did not hold at n=50 and was
retracted.

### Quantitative (ROUGE / BLEU / BertScore F1, n=100)

| Metric        | Base   | SFT        | **DPO (this model)** |
|---------------|--------|------------|----------------------|
| ROUGE-L       | 0.2072 | **0.2331** | 0.2252               |
| BLEU          | 0.0838 | **0.1146** | 0.1034               |
| BertScore F1  | 0.8432 | **0.8541** | 0.8527               |

### Qualitative (GPT-4o Judge, 1–5, n=50)

| Criterion             | Base     | SFT      | **DPO (this model)** |
|-----------------------|----------|----------|----------------------|
| Legal Correctness     | **3.18** | **3.18** | 3.06                 |
| Article Accuracy      | **2.64** | 2.52     | 2.50                 |
| Compliance Alignment  | **3.62** | **3.62** | 3.40                 |
| Clarity               | 4.10     | **4.12** | 3.74                 |

### What the evaluation shows

- **No measurable improvement over Base.** SFT and Base do not differ
  significantly on any criterion. The DPO model scores lower than Base on all
  four, but only Clarity reaches p < 0.05 (−0.36, p ≈ 0.04, paired permutation
  test, not corrected for multiple comparisons).
- **The higher ROUGE/BLEU/BertScore is not evidence of better answers.** Most of
  the test questions were in the training data (issue 1 below).

These results do not show that Base is at a performance ceiling, or that
fine-tuning or self-generated rejections cannot work for this task.

### Known issues

1. **Test questions overlap with training data.** The 100 samples come from the
   dataset used for training; after the 90/10 split, about 90 of them were
   trained on. This favours the fine-tuned models.
2. **Answers were cut off at 512 tokens.** This affected all 100 Base answers,
   51 SFT answers and 68 DPO answers, so incomplete answers were scored.
3. **The Article Accuracy rubric gives 3 points to an answer that cites
   nothing**, which is more than any model's average.
4. **The DPO reference was the base model instead of the SFT model.** The DPO
   loss was therefore already near zero (0.006) at the first logged step. The
   training code has been fixed, but these weights have not been retrained.
5. **Rejected answers were cut at 256 tokens** (278 of 316 reached the limit),
   so length alone often separates chosen from rejected answers.

The [GitHub README](https://github.com/seok-hee97/gdpr-gemma2#evaluation-results)
compares all seven configurations, including later runs on 2,277 samples.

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
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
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

- **Does not exceed Base**: see [Evaluation](#evaluation). Do not deploy this
  model where the base model is available.
- **Snapshot of the regulation**: Trained on a static GDPR Q&A dataset;
  does not reflect post-training case law (CJEU rulings, EDPB guidelines)
  or national supervisory authority decisions.
- **English only**: No multilingual coverage; legal language outside English
  may degrade significantly.
- **Article-citation accuracy**: Average 2.50/5 (vs Base 2.64/5) — the
  model occasionally cites incorrect or non-existent article numbers.
  Always verify citations against the official GDPR text.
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
  note   = {Preliminary evaluation; does not outperform the base model
            gemma-2-2b-it. See the model card for known issues.}
}
```
