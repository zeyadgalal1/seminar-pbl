# NCM: Next-Concept Modeling (Sudoku rerun)

Seminar and PBL, week 3. A rerun of the authors' released Sudoku models on CPU.
No model is trained here; the model code and weights are the authors' work.

- Paper: https://arxiv.org/abs/2610.14162
- Code (MIT license): https://github.com/HazyResearch/ncm
- Weights and data: https://huggingface.co/collections/hazyresearch/ncm

## Run (Windows PowerShell, Python 3.10+, git)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_sudoku.py --n 20
python run_sudoku.py
```

Outputs are saved in `results/`. Each difficulty is run twice: with the shipped
config (soft decisions on) and with soft decisions off.

## Puzzles solved (%), as published

| Source | Easy | Medium | Hard |
|---|---|---|---|
| Paper | 99.5 | 96.5 | 86.1 |
| Authors' code README (soft decisions) | 99.55 | 97.75 | 90.05 |
