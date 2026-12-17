# GDPR-Gemma-2-2B
## GDPR Compliance Assistant: AI-Powered Data Protection Guidance

🚀 **Project Highlights:**
- Research project: fine-tuning a small open model for GDPR Q&A, with the negative results documented
- Fine-tuned Google's Gemma 2B using a 3-Stage Training Pipeline (SFT -> Dynamic Rejection -> DPO)
- Implemented QLoRA for efficient, resource-friendly training
- Qualitative evaluation using LLM-as-a-judge (GPT-4o)

> **Status (2026-12-17):** after retraining with [the known issues](#known-issues-with-the-first-models) fixed, one model scores above the base `gemma-2-2b-it` on 63 held-out questions: DPO with externally written rejections (DPO v3b-external). The gain in Article Accuracy holds across the questions. The gain in Legal Correctness comes mainly from 20 questions that begin with an instruction text also used in training; on the other 43 it is not significant. Every other fine-tuned model tested on these questions scores below Base on at least two of the four criteria. DPO v3b-external is the model published on Hugging Face since 2026-12-16; the earlier one, DPO v1, scores lowest and is kept there under the tag `dpo-v1`. This is not a legal-advice tool.

## Project Description
This project fine-tunes Google's Gemma 2 2B (`gemma-2-2b-it`) for English Q&A about the GDPR (General Data Protection Regulation),
and measures whether supervised fine-tuning (SFT) and Direct Preference Optimization (DPO) improve on the base model.

🔗 **Hugging Face Model:** [cycloevan/gdpr_gemma-2-2b](https://huggingface.co/cycloevan/gdpr_gemma-2-2b) — merged model, plus the DPO v3b-external and SFT v2b adapters in `adapters/`
📊 **Datasets:** [SFT pairs](https://huggingface.co/datasets/cycloevan/gdpr-sft-2277-combined), [DPO pairs](https://huggingface.co/datasets/cycloevan/gdpr-dpo-2277-targeted), [held-out answers and judge scores](https://huggingface.co/datasets/cycloevan/gdpr-gemma2-heldout-eval)
📚 **GitHub Repository:** [seok-hee97/gdpr-gemma2](https://github.com/seok-hee97/gdpr-gemma2)

## Key Features

- **GDPR Focus:** Fine-tuned on English GDPR question–answer pairs.
- **DPO with two rejection sources:** self-generated rejections from the SFT model, and targeted rejections written by an external LLM.
- **Resource Efficient:** Implements 4-bit quantization using QLoRA for efficient training on standard hardware.
- **Comprehensive Evaluation:** Combines ROUGE/BLEU scores with qualitative assessment via GPT-4o.

## Technical Specifications

- **Base Model:** `google/gemma-2-2b-it`
- **Fine-tuning Method:** 3-Stage Pipeline (SFT -> Dynamic Rejection -> DPO)
- **Training Dataset:** [sims2k/GDPR_QA_instruct_dataset](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_dataset)
- **Quantization:** 4-bit (QLoRA)
- **Judge Model:** `gpt-4o` (OpenAI API) for qualitative evaluation.

----------------------------------------------------------------------------------------------------------------------------

## Project Structure

```text
/gdpr-gemma2
├── src/                    # Source Modules
│   ├── config.py           # Hyperparameters & Local Paths
│   ├── data_loader.py      # SFT data loading and formatting
│   ├── download_data.py    # Download the training data of the published model
│   ├── sft_train.py        # [Stage 1] Knowledge injection
│   ├── generate_rejections.py # [Stage 2] Dynamic data prep (Dynamic Rejection)
│   ├── generate_sft_data.py   # Synthetic SFT data (Upstage Solar)
│   ├── generate_targeted_rejections.py # [Stage 2, alternative] Targeted rejections (GPT-4o-mini)
│   ├── dpo_train.py        # [Stage 3] Preference alignment
│   ├── inference.py        # Hybrid inference engine
│   ├── eval.py             # ROUGE/BLEU/BertScore Evaluation
│   ├── judge.py            # LLM-as-a-judge (GPT-4o) Assessment
│   ├── compare_results.py  # Model comparison: permutation tests, repetition, citations
│   ├── dev_check.py        # Choose a DPO checkpoint on dev questions (repetition, then judge score)
│   ├── filter_rejections.py # DPO pair quality filter (length/citation bias)
│   ├── diagnose_prompt.py  # Prompt-format A/B diagnostic
│   ├── push_datasets.py    # Push SFT/DPO datasets to HF Hub
│   └── push_to_hub.py      # Merge LoRA adapter, then push weights, card and terms in one commit
├── scripts/                # Runpod GPU pod: setup, re-evaluation, retraining
├── tests/                  # Training format, DPO reference, checkpoint rule, web app
├── data/                   # Dataset storage (.cache included)
├── models/                 # Model artifacts (Base/SFT/DPO)
├── eval/                   # Evaluation results and LLM-judge reports
├── licenses/gemma/         # Gemma Terms of Use and NOTICE, uploaded with the weights
├── LICENSE                 # MIT, for the code in this repository
├── app.py                  # Streamlit Web Interface
├── Dockerfile              # Containerized Deployment
└── requirements.txt        # Python dependencies
```

## Getting Started

### 1. Environment Setup
```bash
conda create -n gdpr-env python=3.11 -y
conda activate gdpr-env
pip install -r requirements.txt
```

The base model `google/gemma-2-2b-it` is gated: accept its terms on Hugging Face and put `HF_TOKEN=...` in `.env` (see `.env.example`). It is downloaded on first use.

### 2. Reproduce the Published Model
On a GPU with 24 GB (a Runpod PyTorch image was used):
```bash
bash scripts/setup_runpod.sh     # pinned packages in /workspace/venv, base model
bash scripts/retrain_runpod.sh   # training data, SFT v2b, both DPO v3b models, held-out evaluation
```
The script downloads the two training files from Hugging Face (`python -m src.download_data` does only that). When several DPO checkpoints qualify, it prints the judge commands that decide between them; run those with `OPENAI_API_KEY` set, then run the script again. `SEED=43 bash scripts/retrain_runpod.sh` repeats everything with another training seed, next to the first run. Only the default seed has been trained so far.

### 3. Run the Stages One by One
With the defaults below, the stages use the original 316 pairs and self-generated rejections. This is the project's first design, **not** the recipe of the published model, and it scored below Base:

1. **Stage 1 (SFT):** Teach the model GDPR facts.
   ```bash
   python -m src.sft_train
   ```
2. **Stage 2 (Data Prep):** Generate real-world rejections from the SFT model (Dynamic Rejection).
   ```bash
   python -m src.generate_rejections
   ```
3. **Stage 3 (DPO):** Align the model to prefer expert answers over SFT errors.
   ```bash
   python -m src.dpo_train
   ```
   The reference model is a frozen copy of the SFT adapter, so the first logged loss should be about 0.69.
   An output directory that already has checkpoints is refused; pass `--resume` to continue the same run.

   DPO over-trains within tens of steps here, and the eval loss does not show it. To choose a checkpoint as for the retrained models, save every 10 steps (`--max_steps 300 --stop_at 50 --save_steps 10 --save_total_limit 0`) and compare the checkpoints on questions kept out of training with `src/dev_check.py`; `scripts/retrain_runpod.sh` does both.

### 4. Evaluation & Inference
- **Benchmark:** `python -m src.eval --model_path <adapter dir or base> --output_csv <file>`
  Without `--model_path` it evaluates the published adapter, downloaded if it is not in `models/`. Defaults to the held-out [sims2k/GDPR_QA_instruct_eval_dataset](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_eval_dataset) (63 questions) and 1,536 new tokens. Each answer is saved as it is generated; pass `--resume` to continue an interrupted run.
- **Qualitative Judge:** `python -m src.judge --input_csv <eval file> --output_csv <file>`
  Judges every answer with GPT-4o; `--resume` works the same way.
- **Comparison:** `python -m src.compare_results --dir <results dir>` prints judge means with paired permutation tests against Base, plus truncation, repetition and citation counts.
- **On a Runpod GPU pod:** `bash scripts/reeval_runpod.sh` re-evaluates Base, SFT v1, DPO v1 and SFT v2 (the adapters of the last three are not published), or the models named in `MODELS`. Training needs 24 GB of GPU memory: the self-play DPO peaked at 23.1 GiB on an RTX 3090. Options are listed at the top of each script.
- **Web Assistant:** `streamlit run app.py`
  Uses the published adapter and downloads it if needed. A GPU is recommended: a MacBook Air M1 with 16 GB reached about 1 token per second with little free memory, so one answer (569 tokens on average) takes around 10 minutes.
- **Tests:** `pip install pytest && python -m pytest tests`. The training tests run on the CPU with a tiny model and need the `gemma-2-2b-it` tokenizer in `models/`.

## Evaluation Results

### Held-out evaluation

63 questions from [sims2k/GDPR_QA_instruct_eval_dataset](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_eval_dataset), none of which are in the training data (20 of them begin with an instruction text that is, see below). Up to 1,536 new tokens, one `<bos>`, 4-bit weights, temperature 0.1, top_p 0.2, a fixed seed per question. Every answer was judged by GPT-4o (`gpt-4o-2024-08-06`, temperature 0, 1–5 scale). Base and the first models were run on an RTX 3070 on 2026-12-15, the retrained models on an RTX 3090 on 2026-12-16. All answers and scores are published as [cycloevan/gdpr-gemma2-heldout-eval](https://huggingface.co/datasets/cycloevan/gdpr-gemma2-heldout-eval).

#### Retrained models (2026-12-16)

| Model | Training |
|---|---|
| Base | `gemma-2-2b-it`, no fine-tuning |
| SFT v2b | SFT on 2,277 pairs (316 original + 1,961 synthetic) |
| DPO v3b-selfplay | SFT v2b + DPO on rejections generated by SFT v2b (275 training pairs); checkpoint at step 10, after 40 pairs |
| DPO v3b-external (published on Hugging Face) | SFT v2b + DPO on targeted rejections from GPT-4o-mini (1,986 training pairs); checkpoint at step 30, after 120 pairs |

**Judge scores.** In brackets: difference from Base and p from a paired permutation test (10,000 sign flips, not corrected for multiple comparisons).

| Criterion | Base | SFT v2b | DPO v3b-selfplay | DPO v3b-external |
|---|---|---|---|---|
| Legal Correctness | 2.98 | 2.81 (−0.17, p=0.14) | 2.54 (−0.44, p<0.001) | **3.19** (+0.21, p=0.01) |
| Article Accuracy | 2.45 | 2.56 (+0.10, p=0.54) | 2.11 (−0.35, p=0.03) | **3.03** (+0.58, p<0.001) |
| Compliance Alignment | 3.54 | 3.16 (−0.38, p=0.005) | 2.92 (−0.62, p<0.001) | **3.67** (+0.13, p=0.23) |
| Clarity | 4.16 | 3.54 (−0.62, p<0.001) | 3.16 (−1.00, p<0.001) | **4.17** (+0.02, p=1.0) |

**Automatic metrics and answer behaviour** (63 answers per model)

| | Base | SFT v2b | DPO v3b-selfplay | DPO v3b-external |
|---|---|---|---|---|
| ROUGE-L | 0.190 | **0.207** | 0.199 | 0.183 |
| BLEU | 0.093 | **0.138** | 0.122 | 0.128 |
| BERTScore F1 | 0.847 | 0.850 | 0.849 | **0.854** |
| Mean new tokens | 938 | 672 | 766 | 569 |
| Answers cut off at 1,536 tokens | 3 | 7 | 16 | **0** |
| Answers that repeat themselves | 4 | 14 | 22 | **0** |
| Answers citing at least one article | 50 | 56 | 47 | **61** |
| Cited articles also in the reference (precision) | 0.40 | 0.55 | **0.57** | 0.35 |
| Reference articles also cited (recall) | 0.32 | 0.32 | 0.23 | **0.44** |

What these results show:
- **Over all 63 questions, DPO v3b-external scores above Base on Legal Correctness and Article Accuracy**, also after Holm correction over the four criteria (p = 0.03 and p < 0.001), and level with it on Compliance Alignment and Clarity. It is also above SFT v2b, the model it started from, and above DPO v3b-selfplay on all four criteria (p < 0.001).
- **Only the gain in Article Accuracy holds for new kinds of instructions.** 20 of the 63 questions begin with the same "Create a detailed step-by-step guide…" text as 44 training pairs, followed by a question that is not in the training data. The gain in Legal Correctness comes mainly from those 20:

  | DPO v3b-external, difference from Base | Instruction text also in training (20) | Other questions (43) |
  |---|---|---|
  | Legal Correctness | +0.45 (p=0.003) | +0.09 (p=0.43) |
  | Article Accuracy | +0.60 (p=0.002) | +0.57 (p<0.001) |
  | Compliance Alignment | +0.40 (p=0.08) | 0.00 (p=1.0) |
  | Clarity | +0.10 (p=0.69) | −0.02 (p=1.0) |

  This split was made after the results were known and the groups are small, so it is a caution, not a separate finding. On the other 43 questions the model is still above SFT v2b on all four criteria (p ≤ 0.01).
- **It no longer repeats itself.** No answer loops or is cut off, against 14 looping answers for SFT v2b. This is not the whole gain: on the 58 questions where neither Base nor this model loops or is cut off, it is still ahead on Legal Correctness (+0.19, p=0.03) and Article Accuracy (+0.54, p<0.001).
- **Self-generated rejections made the model worse.** DPO v3b-selfplay is below SFT v2b on all four criteria (p ≤ 0.02). Only its step-10 checkpoint passed the repetition check; from step 20 on it repeated itself more than SFT v2b.
- **SFT alone stays below Base** on Compliance Alignment and Clarity. SFT v2b does not differ significantly from the first SFT v2, so the corrected prompt format made no measurable difference.

What they do not show:
- **Which change made the difference.** Compared with the first DPO v3-external, the reference model, the prompt, the SFT model and the number of steps all changed (30 steps instead of 500). That first model was not evaluated on these questions.
- **That the citations can be trusted.** 3.03 out of 5 is still low. The model cites in more answers, which the Article Accuracy rubric rewards, and it finds more of the reference's articles, but the share of its citations that match the reference is not higher than for Base. Some answers are confidently wrong: asked about the dispute resolution procedure in Article 65(1)(a), it described an internal company process.
- **How stable the result is.** Each model was trained once and answered each question once, and there is one judge and one reference set. Base also ran before the generation-cache fix described below and the retrained models after it, which adds noise but no known bias.

**How the DPO checkpoints were chosen.** On 64 questions that no training stage used, checkpoints that looped or were cut off more often than SFT v2b were excluded; of the others, the one with the highest mean judge score was taken (`gpt-4o-mini`, to save cost). The held-out questions played no part. A first rule that looked only at repetition was replaced before any held-out answer existed, because it ignored quality: the external checkpoint at step 150 hardly repeats itself, but its answers had already become worse.

| DPO v3b-external, step | SFT v2b | 10 | 20 | **30** | 40 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Looping or cut off (of 64) | 3 | 3 | 1 | **1** | 0 | 0 | 0 | 1 | 4 | 7 | 7 |
| Mean judge score (dev) | 4.25 | 4.31 | 4.41 | **4.43** | 4.38 | 4.31 | 4.09 | 4.02 | – | – | – |

| DPO v3b-selfplay, step | SFT v2b | **10** | 20 | 30 | 40 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Looping or cut off (of 64) | 3 | **3** | 6 | 16 | 16 | 12 | 22 | 43 | 44 |

The dev scores come from another judge and other questions, so they cannot be compared with the held-out scores.

#### First models, trained before the fixes (2026-12-15)

| Model | Training |
|---|---|
| Base | `gemma-2-2b-it`, no fine-tuning |
| SFT v1 | SFT on the original 316 pairs |
| DPO v1 (on Hugging Face until 2026-12-16, now tag `dpo-v1`) | SFT v1 + DPO on 316 self-generated rejections |
| SFT v2 | SFT on 2,277 pairs (316 original + 1,961 synthetic) |

**Judge scores.** In brackets: difference from Base and p from a paired permutation test (10,000 sign flips, not corrected for multiple comparisons).

| Criterion | Base | SFT v1 | DPO v1 | SFT v2 |
|---|---|---|---|---|
| Legal Correctness | **2.98** | 2.70 (−0.29, p=0.004) | 2.25 (−0.73, p<0.001) | 2.70 (−0.29, p=0.03) |
| Article Accuracy | 2.45 | 2.15 (−0.31, p=0.03) | 1.75 (−0.69, p<0.001) | **2.49** (+0.02, p=1.0) |
| Compliance Alignment | **3.54** | 3.02 (−0.52, p<0.001) | 2.51 (−1.03, p<0.001) | 2.98 (−0.56, p<0.001) |
| Clarity | **4.16** | 3.59 (−0.57, p<0.001) | 2.60 (−1.56, p<0.001) | 3.43 (−0.73, p<0.001) |

Article Accuracy is left out for answers to questions that involve no article (one Base and one SFT v1 answer).

**Automatic metrics and answer behaviour** (63 answers per model)

| | Base | SFT v1 | DPO v1 | SFT v2 |
|---|---|---|---|---|
| ROUGE-L | 0.190 | **0.207** | 0.168 | 0.204 |
| BLEU | 0.093 | **0.131** | 0.076 | 0.128 |
| BERTScore F1 | 0.847 | 0.849 | 0.837 | **0.850** |
| Mean new tokens | 938 | 665 | 1,176 | 735 |
| Answers cut off at 1,536 tokens | **3** | 9 | 41 | 11 |
| Answers that repeat themselves | **4** | 14 | 37 | 16 |
| Answers citing an article number above 99 | **0** | 1 | 14 | 1 |

An answer "repeats itself" when some 6-word sequence (digits normalised) occurs 10 or more times. The GDPR has 99 articles, so a higher number is invented. Both tables come from `python -m src.compare_results --dir eval/heldout`, run on the outputs of `scripts/reeval_runpod.sh` and `src.judge`.

Each model answered every question once, so the scores include some sampling noise. A repeat of one SFT v2 question with the same seed gave a different, much longer answer, because the generation cache carried over from earlier questions. The evaluation code now starts every question with a new cache; the results here were made before that change.

**Check: the format the models were trained on.** The fine-tuned models were trained on prompts with two `<bos>` tokens and no system prompt (issues 9 and 10), but the evaluation above sends one `<bos>` and the system prompt, as the app does. To see whether that difference lowered their scores, all three were evaluated again on the same 63 questions in the format they were trained on (`python -m src.eval --prompt_bos double --prompt_format question`). Each cell shows the score in the evaluation format → the score in the training format.

| | Base | SFT v1 | DPO v1 | SFT v2 |
|---|---|---|---|---|
| Legal Correctness | 2.98 | 2.70 → 2.49 | 2.25 → 2.37 | 2.70 → 2.75 |
| Article Accuracy | 2.45 | 2.15 → 1.87 | 1.75 → 1.68 | 2.49 → 2.41 |
| Compliance Alignment | 3.54 | 3.02 → 2.87 | 2.51 → 2.67 | 2.98 → 3.06 |
| Clarity | 4.16 | 3.59 → 3.44 | 2.60 → 2.79 | 3.43 → 3.54 |
| Answers that repeat themselves | 4 | 14 → 16 | 37 → 31 | 16 → 14 |
| Answers citing an article number above 99 | 0 | 1 → 5 | 14 → 3 | 1 → 0 |

In the training format, SFT v1 and DPO v1 are below Base on all four criteria (p < 0.001 for each). SFT v2 is below Base on Compliance Alignment (−0.48, p = 0.003) and Clarity (−0.62, p < 0.001); its Legal Correctness (−0.24, p = 0.06) and Article Accuracy (−0.06, p = 0.77) do not differ significantly. Between the two formats, only SFT v1 changes significantly, and it scores lower in its training format (Legal Correctness −0.21, p = 0.046; Article Accuracy −0.27, p = 0.026).

What the results of the first models show:
- **All three fine-tuned models score below Base** on unseen questions, most of them significantly. The only exception is SFT v2's Article Accuracy, which is level with Base.
- **DPO v1, the model published on Hugging Face at the time, scores lowest.** Two thirds of its answers run to the token limit, most of those repeat the same phrase, and 14 cite articles that do not exist.
- **ROUGE and BLEU rank the SFT models above Base, while the judge ranks them below.** Matching the reference wording does not mean the answer is correct.
- **Repetition explains much of the gap, not all of it.** Answers that repeat or are cut off score far lower (SFT v2 Legal Correctness 1.75, against 3.02 for its other answers). On the questions where neither Base nor the model repeats or is cut off, the gap shrinks, but Base still scores higher on most criteria. That subset is chosen after seeing the answers, so it is only indicative.
- **The prompt format does not explain the gap.** No fine-tuned model scores significantly higher in the format it was trained on, and the pattern against Base stays the same. The loss in quality comes from the training as it was done (see Known issues).
- The earlier evaluation on training questions (below) found SFT v1 and SFT v2 level with Base. That evaluation favoured the fine-tuned models, as expected.

### Earlier evaluation on training questions (superseded)

> These numbers come from questions the models were trained on, with answers cut at 512 tokens and an Article Accuracy rubric that gave 3 points for citing nothing (issues 1–4 below). They are kept for the record; use the held-out results above.

Run on DGX Spark: ROUGE / BLEU / BertScore on 100 samples, GPT-4o as judge (1–5 scale) on 50 samples.

| Model | Training |
|---|---|
| Base | `gemma-2-2b-it`, no fine-tuning |
| SFT v1 | SFT on the original 316 pairs |
| DPO v1 (on Hugging Face until 2026-12-16, now tag `dpo-v1`) | SFT v1 + DPO on 316 self-generated rejections |
| DPO v2 | SFT v1 + DPO on 103 filtered pairs, IPO loss, β=0.3 |
| SFT v2 | SFT on 2,277 pairs (316 original + 1,961 synthetic) |
| DPO v3-selfplay | SFT v2 + DPO on 316 self-generated rejections |
| DPO v3-external | SFT v2 + DPO on 2,277 targeted rejections from GPT-4o-mini |

| Metric (n=100) | Base | SFT v1 | DPO v1 | DPO v2 | SFT v2 | DPO v3-selfplay | DPO v3-external |
|---|---|---|---|---|---|---|---|
| ROUGE-L | 0.2072 | 0.2331 | 0.2252 | 0.2165 | 0.2289 | 0.1448 | 0.1487 |
| BLEU | 0.0838 | 0.1146 | 0.1034 | 0.1045 | 0.1102 | 0.0290 | 0.0645 |
| BertScore F1 | 0.8432 | 0.8541 | 0.8527 | 0.8486 | 0.8525 | 0.8390 | 0.8236 |

| Judge criterion (n=50) | Base | SFT v1 | DPO v1 | DPO v2 | SFT v2 | DPO v3-selfplay | DPO v3-external |
|---|---|---|---|---|---|---|---|
| Legal Correctness | 3.18 | 3.18 | 3.06 | 2.86 | 2.96 | 1.98 | 2.50 |
| Article Accuracy | 2.64 | 2.52 | 2.50 | 2.50 | 2.50 | 2.06 | 2.02 |
| Compliance Alignment | 3.62 | 3.62 | 3.40 | 3.18 | 3.48 | 2.20 | 2.94 |
| Clarity | 4.10 | 4.12 | 3.74 | 3.32 | 3.86 | 2.36 | 2.92 |

On these questions no fine-tuned model was significantly better than Base; both DPO v3 models were significantly worse on all four criteria (p < 0.001). The DPO v3 models were not re-evaluated on the held-out set because their training runs were flawed (issues 5, 6 and 8); the retrained DPO v3b models above replace them.

### Known issues with the first models

**Evaluation** (issues 1–4 affect only the earlier evaluation; the held-out evaluation fixes them)
1. **The test questions came from the training set.** `train[:100]` is part of the data used for every fine-tuned model; after the 90/10 split, about 90 of the 100 questions were trained on.
2. **Answers were cut off at 512 tokens.** All 100 Base answers hit the limit, against 51 for SFT v1 and 68 for DPO v1. The judge scored incomplete answers.
3. **The Article Accuracy rubric gave 3 points to an answer that cites nothing**, which is more than any model's average. It rewarded not citing. The revised rubric gives 1 when an article is needed but none is cited.
4. **One judge pass on 50 samples.** The held-out evaluation judges every answer at temperature 0.

**Training** (these affect SFT v1 and v2 and every DPO model up to v3, not the retrained models)

5. **The DPO reference was Base instead of the SFT model** in every DPO run.
6. **DPO v3-selfplay was trained on two different rejection sets.** The training log and the two saved rejection files indicate that the run stopped at step 71 and continued after the rejections had been regenerated with a longer token limit.
7. **DPO v1 rejections were cut at 256 tokens** (278 of 316 reached the limit). This explains most of the length gap between chosen and rejected answers.
8. **DPO v3-external was over-optimised.** The log-probability of the *chosen* answers fell from −755 at step 100 to −1395 at the saved step 500, and a few outputs contain stray tokens.
9. **Every training prompt started with two `<bos>` tokens.** The chat template already adds `<bos>`, and the tokenizer added a second one in SFT training, DPO training (TRL 0.8.6), rejection generation and the earlier evaluations.
10. **Training and inference used different prompts.** Training sent the bare question; evaluation and the app send the system prompt, then `Question: …`. DPO answers also ended with `<eos>` instead of the `<end_of_turn>` that SFT and the chat template use.

The training code now fixes issues 5–7, 9 and 10: SFT adapter as DPO reference, `--resume` only for an unchanged run, 1,536-token rejections, and one `<bos>` with the same prompt (`src/prompts.py`) in every stage. Issue 8 came back even with the correct reference: the log-probability of the chosen answers fell from −721 at step 10 to −1121 at step 100 and −1506 at step 300. The retrained models avoid it by stopping early (see above).

## Limitations & Future Improvements

### Current Limitations
- **A modest gain at best** — only DPO v3b-external scores above the base model, in a single training run. The gain in Article Accuracy holds across the questions; the gain in Legal Correctness is clear only where the instruction text also occurs in training.
- **Repetition** — every fine-tuned model except DPO v3b-external often repeats a phrase until the token limit (14–37 of 63 answers, against 4 for Base).
- **Unreliable article citations** — Article Accuracy averages 1.75–3.03 out of 5 across all models, including Base. Check every citation against the regulation.
- **English only** — the training data is English.
- **Static knowledge** — does not cover EDPB guidelines, CJEU rulings or national authority decisions published after training.

### Experiments Log
| Experiment | Question | Result |
|---|---|---|
| n=10 → n=50 re-evaluation | Was DPO's lead over Base at n=10 real? | No. It disappeared at n=50 |
| Prompt format test | Does the system prompt added at inference hurt the fine-tuned models? | No visible difference (3 questions, 2 formats, 3 models) |
| DPO v2: filtering + IPO + β=0.3 | Does cleaner preference data help? | Scores dropped. Three changes were made at once, so the cause is unknown |
| SFT v2: 316 → 2,277 pairs | Does more SFT data help? | No significant change on training questions; on held-out questions SFT v2 ≈ SFT v1, both below Base |
| DPO v3: self-generated vs external rejections | Which rejection source works better? | Inconclusive (issues 5, 6 and 8); repeated with v3b below |
| Held-out re-evaluation (63 questions) | Do the first fine-tuned models beat Base on unseen questions? | No. All three score lower; DPO v1 lowest |
| SFT v2b: corrected prompt format | Does training on the inference prompt with one `<bos>` help? | No significant difference from SFT v2 |
| DPO v3b: corrected reference, early stop | Which rejection source works better? | External: above Base on Article Accuracy, and on Legal Correctness mainly for instruction texts seen in training. Self-generated: below the SFT model it started from |

### Next Steps
- Repeat the DPO v3b-external training with other seeds (`SEED=43 bash scripts/retrain_runpod.sh`), and judge it with a second model, to see how stable the gain is.
- Evaluate on more questions whose instruction text does not occur in training.
- Retrieval over the GDPR text is the natural approach to citation errors, but is out of scope for this project.

## License

The code in this repository is released under the [MIT License](LICENSE). It does not cover the model weights or the datasets:

- **Weights:** the fine-tuned weights are a derivative of Gemma 2 and are subject to the [Gemma Terms of Use](licenses/gemma/GEMMA_TERMS_OF_USE.md), including the [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy).
- **Datasets:** each dataset on Hugging Face states its license on its own card.

---

## References

### Model & Official Docs
- [Gemma — Official site](https://ai.google.dev/gemma/)
- [Gemma 2 model card](https://ai.google.dev/gemma/docs/model_card_2#model_information)
- [Gemma 2 announcement](https://blog.google/technology/developers/google-gemma-2/)
- [Gemma docs](https://ai.google.dev/gemma/docs)
- [Gemma Cookbook (GitHub)](https://github.com/google-gemini/gemma-cookbook)
- [Aligning DPO Gemma 2B-it (Cookbook notebook)](https://github.com/google-gemini/gemma-cookbook/blob/main/Gemma/Aligning_DPO_Gemma_2b_it.ipynb)

### Datasets
- [sims2k/GDPR_QA_instruct_dataset (HF)](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_dataset) — primary training set
- [sims2k/GDPR_QA_instruct_eval_dataset (HF)](https://huggingface.co/datasets/sims2k/GDPR_QA_instruct_eval_dataset) — held-out evaluation set (63 questions)
- [tamjidrahat/gdpr-dataset (GitHub)](https://github.com/tamjidrahat/gdpr-dataset)
- [Is Your Policy Compliant? — ACM paper (2022)](https://dl.acm.org/doi/10.1145/3559613.3563195)

### Fine-tuning Techniques (QLoRA · LoRA · DPO)
- [Fine-tuning Gemma with QLoRA — Google Developer Experts](https://medium.com/google-developer-experts/fine-tuning-gemma-with-qlora-407e56c36026)
- [Fine-Tune Gemma Using QLoRA — Samvardhan](https://medium.com/@samvardhan777/fine-tune-gemma-using-qlora-%EF%B8%8F-6b2f2e76dc55)
- [Low-Rank Adapter (LoRA) Explained](https://medium.com/@shelikohan/low-rank-adapter-lora-explained-0d3677395639)
- [Fine-tuning LLMs w/ Example Code (YouTube)](https://www.youtube.com/watch?v=eC6Hd1hFvos)
- [Getting Started with Gemma using HuggingFace Libraries](https://medium.com/@coldstart_coder/getting-started-with-googles-gemma-llm-using-huggingface-libraries-a0d826c552ae)
- [Sherlock Holmes Q&A with Gemma fine-tuning (Kaggle)](https://www.kaggle.com/code/lucamassaron/sherlock-holmes-q-a-with-gemma-fine-tuning/notebook)

### Related Projects
- [sims2k/Saul-Instruct-v1-gdpr-finetuned-v5.2 (HF)](https://huggingface.co/sims2k/Saul-Instruct-v1-gdpr-finetuned-v5.2)
- [UKPLab/sentence-transformers (GitHub)](https://github.com/UKPLab/sentence-transformers)

### Domain Background (GDPR & DLP)
- [Data Loss Prevention — an EU/GDPR perspective](https://grcoutlook.com/data-loss-prevention-an-eu-gdpr-perspective/)
- [How Cato uses LLMs to improve Data Loss Prevention](https://www.catonetworks.com/blog/how-cato-uses-large-language-models-to-improve-data-loss-prevention/)

### Korean-language Resources
- [구글의 최첨단 오픈 모델 '젬마(Gemma)' 공개 — Google Korea Blog](https://blog.google/intl/ko-kr/products/explore-get-answers/-gemma-open-models-kr/)
- [Encoder Only 와 Decoder Only 언어모델에 대한 고찰](https://medium.com/@hugmanskj/encoder-only-%EC%99%80-decoder-only-%EC%96%B8%EC%96%B4%EB%AA%A8%EB%8D%B8%EC%97%90-%EB%8C%80%ED%95%9C-%EA%B3%A0%EC%B0%B0-9852213dbb72)
- [Gemma 한국어 요약 모델 파인튜닝 — DEVOCEAN](https://devocean.sk.com/blog/techBoardDetail.do?ID=165703&boardType=techBlog&ref=blog.update.sh)
- [오픈소스 LLM에 새로운 표준 — DEVOCEAN](https://devocean.sk.com/blog/techBoardDetail.do?ID=165709)
- [Gemma 논문 리뷰 — wiz-tech](https://wiz-tech.tistory.com/entry/Gemma-Open-Models-Based-on-GeminiResearch-and-Technology-%EB%85%BC%EB%AC%B8-%EB%A6%AC%EB%B7%B0)

### Community
- [Build with Google AI forum](https://discuss.ai.google.dev/)
- [Gemma developer blog posts](https://developers.googleblog.com/en/search/?query=gemma&product_categories=Gemma)