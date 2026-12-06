# Experiment agent report

## Ablation (mAP50-95 in %, mean +/- std over seeds)

| model | arm | optimiser | seeds | clean val | test | test recall |
|---|---|---|---|---|---|---|
| yolo12n | A | default | 2 | 59.78 +/- 0.54 | 56.81 +/- 0.38 | 77.58 +/- 1.76 |
| yolo12n | B | default | 1 | 59.79 | 57.80 | 79.18 |
| yolo12n | C | default | 1 | 60.30 | 57.87 | 78.33 |
| yolo12n | D | adamw_cos | 1 | 57.96 | 56.09 | 74.65 |
| yolo12n | D | default | 2 | 58.57 +/- 0.06 | 57.60 +/- 0.33 | 78.06 +/- 0.19 |

## Next experiments proposed by the agent (a person approves and launches them)

In the training notebook set MODEL to `yolo12n.pt` and RUNS to:

```
[["A",2,"default"],["C",1,"default"],["C",2,"default"]]
```

## Accuracy, time, energy (laptop GPU working in batches, so these are throughput figures; NOT the Jetson)

| model | size | precision | mAP50-95 % | model ms/image | whole call ms/image | J/image | on Pareto front | timing trusted |
|---|---|---|---|---|---|---|---|---|
| yolo12n-A | 320 | fp16 | 47.00 | 0.27 | 1.27 | 0.031 | yes | yes |
| yolo12n-A | 320 | fp32 | 47.02 | 0.38 | 1.39 | 0.045 | yes | yes |
| yolo12n-A | 416 | fp16 | 54.71 | 0.45 | 1.71 | 0.050 | yes | yes |
| yolo12n-A | 416 | fp32 | 54.72 | 0.67 | 1.91 | 0.084 | no | yes |
| yolo12n-A | 512 | fp16 | 58.29 | 0.57 | 1.96 | 0.077 | yes | yes |
| yolo12n-A | 512 | fp32 | 58.35 | 1.10 | 2.64 | 0.110 | no | yes |
| yolo12n-A | 640 | fp16 | 60.03 | 1.08 | 2.41 | 0.111 | yes | yes |
| yolo12n-A | 640 | fp32 | 60.13 | 1.98 | 3.38 | 0.174 | no | yes |
| yolo12n-C | 320 | fp16 | 46.08 | 0.27 | 1.42 | 0.035 | yes | yes |
| yolo12n-C | 320 | fp32 | 46.15 | 0.40 | 1.77 | 0.046 | no | yes |
| yolo12n-C | 416 | fp16 | 54.04 | 0.45 | 2.18 | 0.057 | no | yes |
| yolo12n-C | 416 | fp32 | 54.07 | 0.68 | 1.87 | 0.082 | no | yes |
| yolo12n-C | 512 | fp16 | 58.52 | 0.60 | 2.52 | 0.079 | yes | yes |
| yolo12n-C | 512 | fp32 | 58.55 | 1.14 | 3.08 | 0.113 | no | yes |
| yolo12n-C | 640 | fp16 | 60.21 | 1.09 | 2.60 | 0.112 | yes | yes |
| yolo12n-C | 640 | fp32 | 60.31 | 1.98 | 3.55 | 0.175 | yes | yes |

## Accuracy against CPU latency (one image at a time, laptop CPU, NOT the Jetson)

| model | size | mAP50-95 % | ms/image (median) | on Pareto front | timing trusted |
|---|---|---|---|---|---|
| yolo12n-A | 320 | 47.02 | 21.24 | yes | yes |
| yolo12n-A | 416 | 54.72 | 28.84 | yes | yes |
| yolo12n-A | 512 | 58.35 | 37.16 | no | yes |
| yolo12n-A | 640 | 60.13 | 55.86 | no | yes |
| yolo12n-C | 320 | 46.15 | 20.72 | yes | yes |
| yolo12n-C | 416 | 54.07 | 28.01 | yes | yes |
| yolo12n-C | 512 | 58.55 | 37.12 | yes | yes |
| yolo12n-C | 640 | 60.31 | 53.74 | yes | yes |

## CPU latency of the deployment loop (laptop CPU)

| model | size | ms mean | ms p95 |
|---|---|---|---|
| yolo12n-A | 320 | 24.60 | 38.45 |
| yolo12n-A | 416 | 31.27 | 42.53 |
| yolo12n-A | 512 | 38.49 | 44.52 |
| yolo12n-A | 640 | 62.72 | 86.90 |
| yolo12n-C | 320 | 21.16 | 25.48 |
| yolo12n-C | 416 | 29.07 | 37.82 |
| yolo12n-C | 512 | 40.91 | 56.35 |
| yolo12n-C | 640 | 58.91 | 88.12 |

## Decisions

- [R1] yolo12n arm B (default) vs baseline: +0.01 points, seed spread 0.54: inconclusive, run another seed.
- [R1] yolo12n arm C (default) vs baseline: +0.52 points, seed spread 0.54: inconclusive, run another seed.
- [R1] yolo12n arm D (adamw_cos) vs baseline: -1.82 points, seed spread 0.54: inconclusive, run another seed.
- [R1] yolo12n arm D (default) vs baseline: -1.22 points, seed spread 0.54: loss.
- [R2] Chosen on clean validation: yolo12n arm C (default).
- [R8] Proposed more seeds for: yolo12n.
- [R5] Accuracy, batched GPU time and energy: 9 of 16 configurations are on the Pareto front.
- [R5] Accuracy against CPU latency: 6 of 8 configurations are on the Pareto front.
- [R4] 48 experiments succeeded and 0 failed or were skipped; all are in runs.jsonl.

## Workflow (from the stages actually run)

```mermaid
flowchart LR
  plan[plan.json]
  plan --> export[export: 8 runs]
  export --> accuracy[accuracy: 16 runs]
  accuracy --> gpu[gpu: 16 runs]
  gpu --> cpu[cpu: 8 runs]
  cpu --> analyse[analyse]
  analyse --> report[report.md]
```

## Rules and their sources

- **R1** A gain or loss is claimed only if it is larger than the spread between seeds; otherwise the result is 'no clear difference'. The threshold is our choice. _Phantom Guardrails (self-improving agents can fix failures that never happened), passages 14019-14020_
- **R2** The model is chosen on clean validation scores, never on test. _Harnesses That Improve Themselves (validation gates, evaluator tampering), passage 8404; using test last is our choice_
- **R3** Stages run in a fixed order and a stage is skipped when what it needs is missing. _SDOF (stage preconditions), passage 11928_
- **R4** Every experiment is logged with its parameters, duration and software versions. _AI Harness Engineering (logs and verification reports), passage 6756_
- **R5** Configurations are compared on accuracy, latency and energy together. _Edge-Constrained UAV Small-Object Detection, passage 17294_
- **R6** Runs trained for under 30 epochs are screening only and do not rank models. The number 30 is our choice. _Same paper: proxy rankings did not necessarily transfer to final AP50:95, passage 17295_
- **R7** A GPU timing is believed only if the model takes longer at the largest image size than at the smallest and the card was not throttled; otherwise it is measured once more, then left off the Pareto front. _our own rule, added after we saw implausible laptop timings; not from a paper_
- **R8** The baseline and the best other arm of each model need 3 seeds; the agent proposes the missing runs and a person approves and launches them. _the challenge rulebook asks for 3 to 5 seeds; the human approval step is our design_
