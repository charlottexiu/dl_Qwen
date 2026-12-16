# Qwen2.5-0.5B-Instruct integer arithmetic with LoRA + GRPO

We improve the frozen Qwen2.5-0.5B-Instruct model on integer arithmetic questions with a single LoRA adapter, trained only with GRPO on `train.csv`. The full write-up is in report.pdf.

| LoRA                         | r = 7, alpha = 14, on `q_proj, k_proj, v_proj, o_proj` in all 24 layers      |
| ---------------------------- | ---------------------------------------------------------------------------- |
| Trainable parameters         | **946,176** (cap 1,000,000)                                                  |
| Prompt                       | `split2` (fixed system rule + 5 hand-worked training examples)               |
| Inference                    | one greedy completion, at most 128 new tokens, starter `reward.parse_answer` |
| Validation accuracy          | 99.3 % (easy 100 %, medium 100 %, hard 98 %)                                 |
| Kaggle (`submission_6a.csv`) | private 0.99047, public 0.97777                                              |
| GPU                          | 1 × NVIDIA Tesla T4 (Kaggle)                                                 |

## Files

| Path | Content |
|---|---|
| `adapter/` | final LoRA adapter (run 6a) |
| `submission_6a.csv` | final Kaggle submission (600 rows, `id,answer`) |
| `improved.py` | training (`train`), inference (`predict`), checkpoint selection (`select`) and prompt probe (`probe`) |
| `reward.py` | starter answer parser and reward, unchanged |
| `baseline.py` | starter GRPO baseline, unchanged |
| `requirements.txt` | pinned versions: transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0 |
| `train.csv`, `validation.csv`, `test.csv` | competition data |
| `notebooks/` | executed Kaggle notebooks with outputs: supplied baseline, runs 5, 6a and 7 |
| `report.pdf` | project report |

## Setup

Python 3 with a CUDA GPU (tested on a T4). The base model `Qwen/Qwen2.5-0.5B-Instruct` is downloaded from the Hugging Face Hub on first use.

```
pip install -r requirements.txt
python reward.py          # parser and reward self-test
```

## Reproduce the submission (inference only)

```
python improved.py predict --prompt split2 --adapter adapter --data test.csv --output submission.csv
```

Score the adapter on validation, with accuracy printed overall and by difficulty:

```
python improved.py predict --prompt split2 --adapter adapter --data validation.csv --output val_predictions.csv
```

Inference uses one greedy completion per question, at most 128 new tokens, the same fixed prompt for every question, and the unchanged starter parser. The answer comes only from the model's text. No calculator, Python arithmetic, sampling or reranking is used.

## Training sequence (seed 42 throughout)

The final adapter is the result of three consecutive GRPO runs. Each run's best checkpoint on validation (`improved.py select`) is the starting point for the next. The settings used for every run are in its notebook output and `stats.json`.

**Run 4**, from the base model. About 785 steps, G = 8, lr 5e-5, beta 0.02. Validation 98.0 %.
```
python improved.py train --preset t4 --output run_t4_seed42_v4 --budget-min 200 --seed 42 --prompt split2 \
  --epochs 1.5 --weights easy=1,mul=0.5,addmul=1,submul=0.5,mulsub=3 --reward strict --work-bonus 0.4 \
  --temperature 0.7 --save-every 100
python improved.py select --prompt split2 --run run_t4_seed42_v4 --data validation.csv
```

**Run 5**, continuing run 4. 259 steps, 89.6 min. Validation 98.7 %, with step 100 the best checkpoint.
```
python improved.py train --preset t4 --output run_t4_seed42_v5 --budget-min 200 --seed 42 --prompt split2 \
  --epochs 1 --weights easy=0.25,mul=0.25,addmul=0.5,submul=0.25,mulsub=2 --reward strict --work-bonus 0.4 \
  --temperature 0.7 --num-gen 16 --lr 2e-05 --beta 0.0 --save-every 50 \
  --init-adapter run_t4_seed42_v4/adapter
```

**Run 6a (final)**, continuing run 5 from step 100. 296 steps, 110 min. Validation 99.3 %, with the final adapter the best checkpoint.
```
python improved.py train --preset t4 --output run_t4_seed42_v6a --budget-min 150 --seed 42 --prompt split2 \
  --epochs 0.5 --weights easy=0.25,mul=0.5,addmul=0.5,submul=0.5,mulsub=2 --reward strict --work-bonus 0.4 \
  --temperature 1.0 --num-gen 32 --prompts-per-step 2 --lr 2e-05 --beta 0.0 --save-every 50 \
  --init-adapter run_t4_seed42_v5/checkpoints/step0100
```

Under `--reward strict`, a correct `NN * NN - NN` answer that does not split the multiplication into tens and ones gets 1.0 − 0.4 = 0.6. The check is a regular expression on the format and does no arithmetic. Runs 4 to 6a were executed with kit version 6 of `improved.py`. The version included here (7) adds the `split3` prompt and `strict3` reward used in run 7.

The supplied baseline (`python baseline.py train --steps 150 --seed 42`) reaches 47.0 % on validation, and the frozen base model with the starter prompt reaches 46.3 %.

## Results

| Model | Easy | Medium | Hard | All | Kaggle public | Kaggle private |
|---|---|---|---|---|---|---|
| Frozen base, starter prompt | 95 % | 41 % | 3 % | 46.3 % | – | – |
| Supplied GRPO baseline | 96 % | 43 % | 2 % | 47.0 % | – | – |
| Frozen base, `split2` prompt | 59 % | 91 % | 74 % | 74.7 % | – | – |
| Run 4 | 100 % | 100 % | 94 % | 98.0 % | 0.97222 | 0.99047 |
| Run 5 | 100 % | 100 % | 96 % | 98.7 % | 0.97222 | 0.99047 |
| **Run 6a (final)** | **100 %** | **100 %** | **98 %** | **99.3 %** | **0.97777** | **0.99047** |
| Run 7 (`split3`, `strict3`) | 100 % | 100 % | 86 % | 95.3 % | 0.93888 | 0.95238 |

## Data use

Training uses only `train.csv`. The few-shot examples in the prompts are training questions whose working was written by hand. Validation was used only for prompt probes and checkpoint selection. No SFT warm start was used.

## Acknowledgements

Starter kit (`baseline.py`, `reward.py`) from the course. Libraries: Hugging Face TRL, PEFT and Transformers. Claude was used as a coding assistant to write the training and inference code and to help design the prompts and reward functions. All experiments were run and checked by the author.
