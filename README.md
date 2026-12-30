# Fine-tuning an LLM to triage train maintenance faults

**Given a technician's fault report from a metro train ("TIMS showed BCU brake fault at car 2530"), predict which of 20 components will need repair. QLoRA fine-tuning lifts Qwen2.5-1.5B-Instruct from 51.8% to 83.0% accuracy on 740 held-out real reports, and cuts off-list answers from 12.7% to 0.1%. A TF-IDF + logistic-regression baseline scores 84.9%: statistically a tie on accuracy (McNemar p = 0.15), and ahead on macro-F1 (0.80 vs. 0.73), mostly because the LLM never gets two ambiguous components right.** The experiment is built to answer whether the LLM is worth its GPU, not to make it look good.

[![CI](https://github.com/dojedaro/qlora-maintenance-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/dojedaro/qlora-maintenance-triage/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dojedaro/qlora-maintenance-triage/blob/main/notebooks/run_experiment.ipynb)

![Accuracy and macro-F1 of the four models](results/model_comparison.png)

## Results

Held-out test set: 740 fault reports, 20 components, never seen in training or model selection.
95% confidence intervals from 2,000 bootstrap resamples.

| Model | Accuracy | 95% CI | Macro-F1 | Off-list answers |
|---|---|---|---|---|
| Majority class | 15.0% | | 0.013 | – |
| Qwen2.5-1.5B-Instruct, zero-shot | 51.8% | 48.2–55.4 | 0.466 | 12.7% |
| **Qwen2.5-1.5B-Instruct + QLoRA** | **83.0%** | 80.3–85.7 | 0.731 | 0.1% |
| TF-IDF + logistic regression | 84.9% | 82.2–87.6 | 0.803 | – |

- **Fine-tuning is what makes the LLM usable.** Zero-shot, the model invents parts ("BCD",
  "Front DT- 3603'A4' door") or answers half a name in 12.7% of reports; after QLoRA it answers
  with an exact component name 99.9% of the time and gains 31 points of accuracy.
- **It ties the classical baseline on accuracy.** The two give different answers on 95 reports;
  exactly one of them is right on 82 (QLoRA on 34, TF-IDF on 48). An exact McNemar test on those
  gives p = 0.15, so neither is better on accuracy at this sample size.
- **It trails on macro-F1** (every component weighted equally): 0.73 vs. 0.80. Paired over the same
  bootstrap resamples, the difference is −0.072 (95% CI −0.108 to −0.034), so this gap is real.
  The per-component chart shows it comes mostly from two components.
- **Zero-shot here means one plain prompt** listing the 20 components. A better prompt, or few-shot
  examples retrieved from past reports, would narrow the gap to the fine-tuned model; see
  Limitations.

![Per-component F1, QLoRA vs. TF-IDF](results/per_component_f1.png)

**Error analysis.** The fine-tuned model never gets two components right (it predicts each one once, wrongly):

- *BCU* (30 test reports): a "BCU brake fault" on the train's display is usually fixed by replacing
  the ACU, so the model answers ACU for 26 of them. TF-IDF, trained with balanced class weights,
  gets 11 right.
- *Clean J Rail* (20 reports): "doors not proven closed" is usually a door roller and sometimes a
  dirty J-rail. The model always answers Door Roller.

The labels record the **repair that was made**, and one symptom can have several repairs. The LLM
learns the most common repair for each symptom; the class-weighted baseline hedges toward rarer
ones. In production this argues for showing a technician the top 2–3 candidates rather than one
answer.

## Follow-up: top-3 suggestions, retrieval vs. fine-tuning, class balance, a second seed

Same 740 test reports ([`extensions.py`](src/maintriage/extensions.py), results in
[`results/extensions/`](results/extensions/)). LLMs are scored here by **ranking** all 20 components by
the probability of generating each name, which gives top-k suggestions and an answer that can never
fall outside the list ([`rank_labels`](src/maintriage/llm.py), tested against a full forward pass).

| Approach | Top-1 | Top-3 | Macro-F1 |
|---|---|---|---|
| TF-IDF + logistic regression | 84.9% | 97.2% | 0.80 |
| Vote of the 5 most similar past reports | 78.8% | – | 0.73 |
| Qwen2.5-1.5B zero-shot | 57.6% | 70.8% | 0.48 |
| Qwen2.5-1.5B + 5 retrieved past reports in the prompt | 69.9% | 87.2% | 0.66 |
| Qwen2.5-1.5B + QLoRA, second seed (43) | 82.4% | **97.4%** | 0.74 |
| Qwen2.5-1.5B + QLoRA, rare components oversampled | 83.8% | 97.2% | 0.75 |

- **Top-3 is what a technician would use, and it is right 97% of the time** for both the fine-tuned
  LLM and TF-IDF, against 82–85% for a single answer.
- **Fine-tuning beats retrieval-augmented prompting by 12–14 points** (82.4–83.8% vs. 69.9% top-1,
  ranked, across both new fine-tuned runs). Showing
  the base model five similar past reports with their repairs helps a lot over zero-shot (+12 points),
  but it does not teach the model this fleet's repair habits the way 2,590 training examples do.
- **The result reproduces:** a second training seed gives 81.6% generated accuracy (82.4% ranked)
  against 83.0% for the first.
- **Class balancing barely helps,** consistent with the error analysis. Oversampling rare components
  to the median count lifts generated macro-F1 from 0.73 (both unbalanced seeds: 0.725–0.731) to 0.75.
  BCU stays at 0–1 of 30 across all three runs (the model still answers ACU, the usual repair), and
  Clean J Rail goes from 0 and 4 of 20 (the two unbalanced seeds) to 5 of 20: the swing between seeds
  is as large as the balancing effect. That is consistent with the ambiguity being in the labels rather
  than in a training imbalance.

## Serving it with vLLM

The adapter was retrained (same config, seed 42) and served three ways on one free-Colab **Tesla T4**,
scoring the same 740 held-out reports each time ([`serve.py`](src/maintriage/serve.py),
[`notebooks/serve_vllm.ipynb`](notebooks/serve_vllm.ipynb), results in
[`results/serving/`](results/serving/)). vLLM 0.34.0, V1 engine; the T4 has no FlashAttention 2, so
vLLM picked its Triton attention backend.

| How it is served | Throughput | Latency per request | Accuracy |
|---|---|---|---|
| transformers `generate`, 4-bit base + LoRA, batches of 16 | 9.7 reports/s | – | 82.4% |
| **vLLM offline batch**, 16-bit base + LoRA | **42.8 reports/s** (4.4x) | – | 83.6% |
| vLLM OpenAI-compatible server, 1 client at a time | 4.9 requests/s | p50 205 ms, p95 245 ms | 83.5% |
| vLLM server, 8 concurrent clients | 23.2 requests/s | p50 337 ms, p95 430 ms | 83.4% |
| vLLM server, 32 concurrent clients | **46.6 requests/s** | p50 661 ms, p95 869 ms | 83.4% |

- **vLLM serves the adapter by name** (`--enable-lora --lora-modules triage=...`) next to the base
  model, so one GPU could host several fine-tuned variants.
- **Concurrency buys throughput at a latency cost:** going from 1 to 32 concurrent clients raises
  throughput 9.5x while p95 latency grows from 0.25 s to 0.87 s. The levels run back to back on the
  same 740 prompts, so the later levels also benefit from a warmer prefix cache.
- **Accuracy is unchanged within noise.** All vLLM runs score 83.4–83.6%, against 82.4% for the
  4-bit transformers path on this retrain (83.0% in the main experiment). The 1.2-point gap is well
  inside the 95% CI of about ±2.7 points and similar in size to retrain noise (82.4% vs. 83.0% for the
  same config), so it is not a real difference. Possible contributors are 16-bit vs. 4-bit base weights
  (the adapter was trained on the 4-bit base) and greedy-decoding nondeterminism across batch sizes;
  this was not isolated.
- **What the 4.4x is not:** a pure engine comparison. The baseline also differs in precision (4-bit)
  and batching (fixed batches of 16 vs. vLLM's continuous batching and (by default) prefix caching, which reuses
  the shared 20-component prompt). It is the speed-up of moving this model from the experiment's
  inference code to a serving engine.
- The 1-client row is request-at-a-time over HTTP and is not comparable to the batch rows; per-request
  latency was not measured for the transformers path.
- One run on one T4, no repeats (so no variance estimate), warm (a 16-request warm-up before each timing); cold start, longer outputs and
  bigger GPUs were not measured.

## Serving it with SGLang, and how it compares with vLLM

The same retrain (same config, seed 42) was served with **SGLang 1.0.1** on a free-Colab **Tesla T4**,
on the same 740 held-out reports and prompts ([`serve.py`](src/maintriage/serve.py),
[`notebooks/serve_sglang.ipynb`](notebooks/serve_sglang.ipynb), results in
[`results/serving_sglang/`](results/serving_sglang/)). SGLang and vLLM pin different PyTorch builds, so
this ran in its own Colab session, which also retrained the adapter and reran the transformers baseline.
On the T4 (compute capability 7.5) SGLang ran with its fallbacks: Triton attention, Triton LoRA kernels,
PyTorch sampling, float16; everything else at defaults.

| How it is served | SGLang | vLLM (earlier session) |
|---|---|---|
| transformers `generate` baseline, same session | 8.3 reports/s, 82.7% | 9.7 reports/s, 82.4% |
| **Offline batch** | **25.8 reports/s (3.1x)**, 83.4% | **42.8 reports/s (4.4x)**, 83.6% |
| Server, 1 client at a time | 4.1 req/s, p95 296 ms | 4.9 req/s, p95 245 ms |
| Server, 8 concurrent clients | 16.3 req/s, p95 600 ms | 23.2 req/s, p95 430 ms |
| Server, 32 concurrent clients | 21.3 req/s, p95 1,817 ms | 46.6 req/s, p95 869 ms |

- **On this GPU, vLLM was faster at every level**: 1.7x SGLang's offline throughput, and 2.2x its
  throughput at 32 concurrent clients with about half the p95 latency (at 1 client the gap, about 20%,
  is within cross-session noise). So for this model on a T4, vLLM is the engine to pick.
- **SGLang still gave a real speed-up over the experiment's inference code** (3.1x offline, measured
  against the baseline in the same session) with accuracy unchanged within noise: 83.4% on every
  SGLang run vs. 82.7% for the baseline (macro-F1 0.743 vs. 0.728).
- **Why vLLM was faster was not profiled.** Both engines used Triton attention on the T4, so the gap is
  not explained by attention kernels alone. Candidates: SGLang's Triton LoRA path and PyTorch sampling
  fallback on pre-Ampere GPUs, and untuned scheduler settings (both engines ran at defaults). On a newer
  GPU, where SGLang can use its FlashInfer kernels, the ranking could differ; that was not tested.
- **Cross-session caveat:** the two engines ran in different Colab sessions (same GPU model, config,
  seed and data, but separate retrains). The same baseline measured 9.7 vs. 8.3 reports/s across the
  two sessions, so cross-session numbers carry roughly ±15% noise (from that one pair); the offline and
  32-client gaps are well beyond that.
  The ratios against each session's own baseline (3.1x vs. 4.4x) are the cleaner comparison.
- One run per engine, warm (16-request warm-up), no repeats; cold start was not compared.
- Getting SGLang onto Colab's Python 3.13 needed a Rust compiler: its pinned `outlines_core` has no
  prebuilt wheel there and builds from source (the notebook installs it first).

## Is the task leaking the answer?

The raw logs concatenate the fault report with the corrective action, which usually names the
replaced part. Training on that would turn triage into reading the answer. So:

- **Only the fault report is used.** [`extract_fault`](src/maintriage/data.py) keeps the fault text
  and cuts everything from the first completed-repair phrase ("replaced", "rectified", "done by",
  "tested ok", …). Requests such as "to replace door roller" stay: that is the technician's
  diagnosis, available at triage time.
- **Duplicates are removed before splitting.** The published train and test splits share hundreds of
  identical rows. Reports that differ only in train or car number count as duplicates, and reports
  filed under conflicting components are dropped rather than resolved arbitrarily. That removes a
  lot: 2,521 of 10,785 rows sit in label conflicts. Most are generic reports whose repair varies
  ("TC reported air-con fault. Unable to …" alone appears 124 times under different components) or
  reports that the repair-text cut leaves too vague ("During DT check")
  ([`data_audit.json`](results/data_audit.json), from `python -m maintriage.data`). Dropping them
  makes the task cleaner but easier than triaging every incoming report.
- **Checked, not assumed** ([`analysis.py`](src/maintriage/analysis.py)):
  - Only 22% of test reports mention their own component's name, and a keyword baseline that
    predicts the named component scores 36.5%. On the 574 reports that do not name it, accuracy
    barely moves (QLoRA 81.2%, TF-IDF 82.2%).
  - 25% of test reports open with the same six words as some training report, mostly templates
    such as "TC reported TIMS showed …". On the 553 test reports with an opening never seen in
    training, accuracy holds (QLoRA 81.6%, TF-IDF 84.5%), so the models are not matching templates.

## How it works

```mermaid
flowchart LR
    R[SMRT maintenance logs<br/>10,785 rows] --> F[Fault report only<br/>repair text cut]
    F --> D[Deduplicate<br/>drop label conflicts]
    D --> K[Top 20 components<br/>3,700 reports]
    K --> S[Stratified split<br/>2,590 / 370 / 740]
    S --> B[TF-IDF + logistic<br/>regression]
    S --> Z[Qwen2.5-1.5B<br/>zero-shot]
    S --> Q[Qwen2.5-1.5B<br/>+ QLoRA]
    B & Z & Q --> E[Same test set,<br/>same metrics]
```

- **Same prompt for both LLM runs** ([`prompts.py`](src/maintriage/prompts.py)): the 20 component
  names and the fault report. A strict parser maps the answer to a component or marks it invalid;
  there is no fuzzy matching that could hide a made-up answer (strict exact-match accuracy is
  reported too: 83.0% for QLoRA).
- **QLoRA** ([`llm.py`](src/maintriage/llm.py)): base model frozen in 4-bit NF4 with double
  quantization; LoRA adapters (r = 16, α = 32) on every linear layer, 18.5M trainable parameters
  (1.2% of the model); loss only on the answer tokens; 2 epochs, cosine schedule, learning rate
  2e-4. Unit tests check the loss mask and that training prompts match generation prompts token
  for token.
- **Cost on a free Colab T4:** 20 minutes of training and 7.6 GB peak GPU memory. The TF-IDF
  baseline trains in about 5 seconds on a laptop CPU.

## Run it

```bash
pip install -e ".[dev]"
python -m maintriage.run --out results --cpu-only   # data pipeline + classical baselines, CPU
pytest
```

The full experiment needs a CUDA GPU: open the notebook with the Colab badge above (T4 runtime),
or run `pip install -e ".[gpu]" && python -m maintriage.run --out results` on a GPU machine. Then:

```bash
python -m maintriage.analysis --results results   # CIs, McNemar, paired macro-F1, leakage checks
python -m maintriage.report --results results     # charts
```

The follow-up experiments run with `python -m maintriage.extensions --out results/extensions`
(GPU, about two hours on a T4; notebook: `notebooks/run_extensions.ipynb`).

`results/` holds the committed run: metrics with the exact library versions, per-class scores,
every test prediction with the raw model output, the analysis and the data audit.

**Provenance.** The GPU run used commit `03f91e0` on a Colab T4 (Python 3.13, torch 2.14,
transformers 5.22, peft 0.21, bitsandbytes 0.50; all in `metrics.json`). A later commit fixed how
`top_components` breaks ties in component counts, which pandas 2 and 3 order differently; the
current code reproduces the run's test set exactly (same 740 reports, identical TF-IDF
predictions), and `analysis.py` refuses to run if the split ever stops matching the predictions.
Dependencies are lower-bounded in `pyproject.toml`; the versions above are the tested set.

## Limitations and next steps

- **Two seeds, one model size.** Next: Qwen2.5-3B/7B to see whether scale closes the macro-F1 gap.
- **Closed label set.** Only the 20 most frequent components (59% of unique reports) are in scope, and
  there is no "other" answer. A production version needs an abstain option, e.g. when the top
  component's ranked probability is low.
- **The labels are repairs, not causes.** Some symptoms map to several valid repairs; neither class
  balancing nor more examples of the same reports resolves that. The repair notes cut from the input,
  or equipment sensor data, are what could.

## Data

[SMRT Maintenance Logs](https://huggingface.co/datasets/ASNIJKDNI/SMRT-Maintenance-Logs) (MIT):
about 10,000 maintenance records from Singapore's SMRT trains, each labeled with the component that
was repaired. The data is downloaded at run time and not redistributed here; the committed
predictions file contains only the fault-report text used as model input, which refers to staff by
role or station code, not by name.

## Stack

Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Datasets, scikit-learn, SciPy,
Matplotlib; pytest and ruff in CI.

## License

MIT
