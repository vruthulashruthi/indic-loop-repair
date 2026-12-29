# Detect early, repair selectively

Code and model outputs for the paper *"Detect early, repair selectively: Self-supervised prediction and repair of repetition loops in small-LLM translation into Indic languages"* (Vruthula Shruthi G S and M. Ganesh Kumar, Amrita Vishwa Vidyapeetham).

Small LLMs that translate English into Hindi, Bengali, Tamil and Telugu often fall into repetition loops under greedy decoding. This repository contains:

- an online loop rule, used both to detect loops and to label training data;
- a linear probe on hidden states that predicts loops before they appear;
- two selective repairs: restart and rollback with an escalating penalty;
- the DRY and no-repeat *n*-gram baselines;
- every evaluation script.

## Setup

```bash
pip install -r requirements.txt
```

Download FLORES-200 and extract it into `data/`, so that `data/flores200_dataset/dev` and `data/flores200_dataset/devtest` exist:
<https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz>

You need a GPU to decode (we used one NVIDIA T4 on Kaggle or Colab). Llama-3.2 is gated on Hugging Face: request access to the model, then set `HF_TOKEN`.

## Reproducing the experiments

| Step | Command |
|---|---|
| Greedy and global-penalty decoding, loop analysis | `python gen_decode.py --model Qwen/Qwen2.5-1.5B-Instruct --split devtest --systems greedy rp1.1 --out results/loop_paper`, then `python analyze.py` |
| Train the probe, then decode devtest with every system | `python adaptive.py --final --systems greedy penalty_all restart rollback probe --out results_final/loop_pilot` |
| Tune DRY / *n*-gram on dev, then run them on devtest | `python adaptive.py --baselines --out results_kaggle` |
| Other models | add `--model Qwen/Qwen2.5-3B-Instruct --bs 32` or `--model meta-llama/Llama-3.2-3B-Instruct --bs 32` |
| DRY on the 3B models | `python adaptive.py --model <model> --bs 32 --final --systems dry:2 --out results_dry3b` |
| Tables (CPU) | `python final_eval.py`, `python final_eval.py 3B`, `python final_eval2.py`, `python dry3b_eval.py` |
| Figures | `python make_figure.py`, `python make_examples.py` |
| LLM-as-judge (unblinding and tests) | `python score_judge.py` and `python score_judge.py hi` |
| Native-speaker Tamil ratings (unblinding and tests) | `python score_human.py` |

All decoding scripts cache every output as JSON and skip work that is already done, so an interrupted run can simply be restarted.

## Included outputs

| Folder | Contents |
|---|---|
| `results/loop_paper/` | Greedy and repetition-penalty translations (Qwen2.5-1.5B/3B, both directions) |
| `results_final/loop_pilot/` | Rollback and probe-triggered rollback outputs, probe results and the dev pilot |
| `results_kaggle/` | Measured restart, DRY and *n*-gram outputs (Qwen2.5-1.5B); all systems for Llama-3.2-3B |
| `results_dry3b/` | DRY outputs for Qwen2.5-3B and Llama-3.2-3B |
| `results_final/*.csv` | The numbers behind every table in the paper |
| `human_eval/` | Items, blind keys and scores of the LLM-as-judge study and of the native-speaker Tamil study |

Each output file holds `hyps` (the translations), `cost` (generated tokens per sentence, discarded ones included) and `trig` (the positions where a repair was triggered).
