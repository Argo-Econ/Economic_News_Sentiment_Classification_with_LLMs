# Economic News Sentiment Classification with LLMs
**In-Context Learning versus LoRA Fine-Tuning**
## Arturo Gonzalez
**aygonzal@andrew.cmu.edu**
CMU — 11967 Large Language Models: Methods and Applications | HW12 Final Project

## Overview

This study compares zero-, one- and few-shot prompting with Low-Rank Adaptation (LoRA) for binary sentiment classification of English-language economic news. The controlled comparison uses the same instruction-tuned Qwen checkpoint, numeric-context prompt, preprocessing and conditional label-likelihood classification rule. Macro-F1 is the primary metric; accuracy, class-specific metrics and computational efficiency are complementary measures.

## Main results

The selected Qwen numeric zero-shot prompt achieved 67.47% development Macro-F1. LoRA-B achieved 71.47% on development data. After freezing these decisions, the methods were evaluated on 382 held-out articles.

| Method | Test accuracy | Test Macro-F1 | Mean latency (ms) | Peak allocated VRAM (MiB) |
|---|---:|---:|---:|---:|
| Optimized ICL | 69.90% | 68.33% | 26.69 | 3250.82 |
| Active LoRA | 78.01% | 75.69% | 34.89 | 3259.13 |
| Merged LoRA | 77.49% | 75.20% | 26.59 | 3250.82 |

Active LoRA improves test Macro-F1 by 7.36 percentage points (95% paired bootstrap interval: 3.63–11.08 pp), updating only 0.141% of model parameters. Merging retains most of this improvement with approximately baseline inference latency. Higher article-level Macro-F1 does not necessarily imply more accurate aggregate economic sentiment measurement.

## Repository layout

The following is the intended replication-package structure. Large artifacts may be distributed separately if necessary; preserve their relative paths after extraction.

```text
HW12/
├── README.md
├── requirements.txt
├── constraints.txt
├── requirements-lock.txt
├── environment.yml
├── notebooks/
│   ├── Stage_01_dataset_analysis.ipynb
│   ├── Stage_02_in_context_learning.ipynb
│   ├── Stage_02B_prompt_refinement.ipynb
│   ├── Stage_03_lora_finetuning.ipynb
│   └── Stage_04_final_evaluation.ipynb
├── src/
│   ├── hw12_icl.py
│   ├── hw12_icl_refined.py
│   ├── compare_refinements.py
│   ├── hw12_lora.py
│   └── hw12_final_eval.py
├── outputs/
│   ├── manifest.json
│   ├── class_counts.csv
│   ├── source_splits.csv
│   ├── train.jsonl
│   ├── dev.jsonl
│   ├── test.jsonl
│   ├── icl/full/
│   ├── lora/full/
│   └── final/{dev,test}/
├── models/lora/full/B/best/
└── report/
```

## 1. Quick verification (CPU only)

Run from the repository root. The following standard-library Python snippet recomputes accuracy and Macro-F1 from the saved paired test predictions, and the exact two-sided McNemar p-value. No model download, GPU or W&B account is needed.

```python
import csv
from math import comb
from pathlib import Path

root = Path('outputs/final/test')
with (root / 'paired_predictions.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 382
assert len({r['articleid'] for r in rows}) == len(rows)
for method in ('icl', 'lora'):
    y = [r['reference'] for r in rows]
    p = [r[method] for r in rows]
    scores = []
    for label in ('negative', 'positive'):
        tp = sum(a == b == label for a, b in zip(y, p))
        fp = sum(a != label and b == label for a, b in zip(y, p))
        fn = sum(a == label and b != label for a, b in zip(y, p))
        scores.append(2 * tp / (2 * tp + fp + fn))
    print(method, 'accuracy:', sum(a == b for a, b in zip(y, p))/len(y),
          'Macro-F1:', sum(scores)/2)
b = sum(r['lora'] == r['reference'] != r['icl'] for r in rows)
c = sum(r['icl'] == r['reference'] != r['lora'] for r in rows)
n = b + c
print('Discordant counts:', b, c)
print('McNemar p:', min(1, 2*sum(comb(n,k) for k in range(min(b,c)+1))/2**n))
```

Expected Macro-F1: ICL 0.683271, active LoRA 0.756909; discordant counts 44 and 13. Merged results and timing measurements are available in `outputs/final/test/summary.csv` and the corresponding repeat files.

## 2. Environment setup

Original environment: Linux, Python 3.11, PyTorch 2.7.1 + CUDA 12.8, NVIDIA A100 80 GB, BF16 and SDPA. Exact installed dependencies are documented in the environment exports. On a compatible CUDA machine:

```bash
conda create -n cmu-11967-hw12 python=3.11 pip -y
conda activate cmu-11967-hw12
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -c constraints.txt
python -m pip check
```

The original notebooks use Google Colab and `/content/HW12`; adapt their root paths for local execution. The final evaluation script accepts `--root`. W&B is optional; do not commit API keys.

## 3. Dataset and model provenance

- Dataset: [MoritzLaurer/sentiment_economy_news](https://huggingface.co/datasets/MoritzLaurer/sentiment_economy_news).
- Dataset revision: `888e9109fc831eb91ef59282cefae052675e6b3a`.
- Partitions: 2,400 training, 600 development, 382 test articles; seed 42.
- Selected base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- Model revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- Selected prompt: numeric-context zero-shot, defined in `src/hw12_icl_refined.py`.
- Selected adapter: LoRA-B, rank 16, alpha 32, learning rate 2e-4, epoch 3; query and value projections.

The manifest records the data revision and partition sizes. If redistribution of article text is not permitted, reconstruct the splits using the data-preparation notebook with the pinned dataset revision and seed rather than publishing the JSONL files. Review prediction and error-analysis artifacts for embedded article text before sharing publicly.

## 4. Reproduce final inference (GPU)

Restore the prepared dataset files and selected adapter at their documented paths. The following commands, run from the repository root, replay development results and reproduce the frozen held-out comparison without retraining:

```bash
python src/hw12_final_eval.py --root . --split dev --repeats 1
python src/hw12_final_eval.py --root . --split test --confirm-test --merged --repeats 3
```

Expected development Macro-F1: 0.6747 (ICL), 0.7147 (active LoRA). Expected test results are listed above. Preserve a copy of original outputs before rerunning because generated files may be overwritten. The test set must not be used for further model selection.

## 5. Full experimental replication

Execute the five notebooks in order: dataset preparation, initial ICL (10 configurations), prompt refinement (7 additional configurations), LoRA (3 configurations, 9 evaluated checkpoints), and final evaluation. The notebooks document the commands, hyperparameters and experimental decisions. Restore the pinned environment and revisions before execution.

## 6. Evidence map for grading

| Report component | Artifact |
|---|---|
| Dataset preparation | `outputs/manifest.json`, `outputs/class_counts.csv` |
| Prompt experiments | `outputs/icl/full/refinement_summary.csv` |
| Fine-tuning | `outputs/lora/full/summary.csv` and training histories |
| Selected checkpoint | `models/lora/full/B/best/` |
| Development replay | `outputs/final/dev/summary.csv` |
| Final metrics and efficiency | `outputs/final/test/summary.csv` |
| Statistical comparison | `outputs/final/test/metrics.json` |
| Paired predictions | `outputs/final/test/paired_predictions.csv` |
| Qualitative analysis | `outputs/final/test/error_examples.csv` |

## 7. Limitations and responsible use

The study uses one training seed and one historical English-language dataset. Possible pretraining contamination, temporal dependence and external-domain generalization were not exhaustively assessed. Hardware and software differences can affect numerical results and latency. Sentiment annotations are subjective; the experiment does not establish forecasting accuracy or financial decision-making usefulness. Future work includes Spanish-language Colombian news, conventional NLP baselines, chronological validation, prevalence estimation and econometric evaluation of sentiment indicators.

Keep credentials, W&B debug logs, caches and redundant archives out of the public repository. Verify dataset and model redistribution permissions before publication.
