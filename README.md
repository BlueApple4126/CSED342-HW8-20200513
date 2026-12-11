# CSED342 HW8 — Implementing a GPT Language Model

A decoder-only Transformer trained from scratch on the supplied TinyStories split. The baseline uses six post-norm blocks, eight attention heads, learned position embeddings, a 128-token context window and the course BPE-512 tokenizer.

[Final report (PDF)](report/final_report.pdf) · [Baseline checkpoint](runs/baseline/best.pt) · [ALiBi checkpoint](runs/refinement/best.pt) · [Assignment handout](assign8.pdf)

## Baseline results

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1587 | 8.0291 | 4,902,400 |

The checkpoint at update 5,000 had the lowest validation loss. The test split was evaluated with that checkpoint. All eight supplied unit tests passed.

## Optional experiment — ALiBi

The refinement replaces the learned position table with eight fixed slopes that penalize attention to more distant tokens. Both models used seed 2026, batch size 16, 5,000 updates, and identical evaluation windows. Each run saw 10,240,000 sampled training targets. The position change removes 32,768 trainable parameters. [ALiBi paper](https://arxiv.org/abs/2108.12409)

| Position representation | Validation PPL ↓ | Parameters |
| :--- | ---: | ---: |
| Learned absolute embeddings | 8.1587 | 4,902,400 |
| ALiBi | 7.4644 | 4,869,632 |

ALiBi lowered validation PPL by 8.51% in this paired experiment. The report includes the learning curves and a validation breakdown by the context available for each prediction.

## Reproduce the results

The submitted runs used Python 3.12.14, PyTorch 2.6.0+cu124, and an NVIDIA GeForce RTX 4060 Laptop GPU. Use Python 3.12 and a hardware-compatible PyTorch build. All commands below run from the repository root. The prepared data and tokenizer are in `data/tinystories_bpe/`.

```bash
git clone https://github.com/BlueApple4126/CSED342-HW8-20200513.git
cd CSED342-HW8-20200513
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On the CSE cluster, request a GPU and install `requirements-cluster.txt` in place of `requirements.txt`.

### Evaluate the included checkpoints

```bash
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
python evaluate.py --module model_refined --checkpoint runs/refinement/best.pt --split val
python analyze_positions.py --device cuda:0
```

The sample in the report uses the script defaults (seed 2026, temperature 0.8, top-k 40 and 128 new tokens). The position analysis scores each validation target once, including the tail of the last block. It groups predictions by their available context within that block.

### Train from scratch

The submitted commands were `python train.py --out runs/baseline --device cuda:0` and `python train.py --module model_refined --out runs/refinement --device cuda:0`. The trainer requires an empty output directory. A fresh clone already contains the two submitted checkpoints, so use new output directories to reproduce the runs:

```bash
python train.py --out runs/reproduce_baseline --device cuda:0
python train.py --module model_refined --out runs/reproduce_refinement --device cuda:0
```

Pass the new checkpoint paths to the evaluation commands above to score those runs. The unchanged training settings are in [configs/small.json](configs/small.json).

[Course template](https://github.com/CSED342-Postech/HW8)
