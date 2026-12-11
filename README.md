# [AAAI'2027] Optimizing What Counts: Augmented and Decoupled Optimization for Quantity Alignment in Text-to-Image Generation
## Installation

```bash
conda env create -f environment.yml
conda activate ado
```

The YOLOCount checkpoint is included in `weights/`. SDXL-Turbo and CLIP weights are downloaded automatically on the first run.

## Run

```bash
python run_ado.py --dataset CoCoCount
python run_ado.py --dataset CoCoCountLarge
```

To process a subset with custom settings:

```bash
python run_ado.py --dataset CoCoCount --start 0 --end 10 --epochs 50 --lr 0.01 --output results
```

