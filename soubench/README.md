# Week 4: SOUBench (small object understanding)

Evaluation of Qwen3-VL-2B-Instruct on a stratified sample of 1,800 questions
(seed 42, 60 per task file, about 9.9% of the benchmark), longest image side 1280 px,
greedy decoding. Paper: https://arxiv.org/abs/2604.22884

| Scenario | Correct | Accuracy |
|---|---|---|
| Driving | 174/360 | 48.33% |
| Underwater | 215/360 | 59.72% |
| Aerial | 546/1080 | 50.56% |
| **Overall** | **935/1800** | **51.94%** |

Full tables are in `results/report_pro.txt`; per-question outputs are in the JSON files.
The ablations use small samples, so their differences are preliminary.
