# NPS-NMR

**An Integrated NMR Platform for Structure Elucidation of New Psychoactive Substances within and beyond Reference Libraries**

![Retrieval and de novo generation, expert-guided retraining, and top-1 and top-5 accuracy across three levels of library coverage](assets/figure1.png)

*Figure 1. Candidate selection and expert feedback.*

## Abstract

New psychoactive substances (NPS) often reach forensic laboratories before reference standards or spectra are available. An integrated nuclear magnetic resonance (NMR) platform elucidates their structures from a molecular formula and one-dimensional ¹H and ¹³C peak lists. It searches spectral and structural libraries covering 1.43 million distinct structures. Independent *de novo* generation extends the search beyond both libraries, and local spectral features help distinguish isomers.

In a retrospective evaluation of 294 samples, the platform achieves top-1 and top-5 accuracies of 83.3% and 94.9%, respectively, versus 75.5% and 87.4% for the best of six comparator configurations. The gain in top-1 accuracy over generation alone is 8.2 percentage points.

Expert review of a separate blind test reveals recurrent misassignments of pyrrolidine rings as open-chain alkenes. These errors prompt a check of vinylic proton integrals and targeted sampling of 210 pyrrolidine-containing structures across diverse scaffolds for NMR simulation. For 26 pyrrolidine-containing benchmark samples, retraining with these spectra increases the proportion of top-ranked generated structures containing the ring from 80.8% to 100% and the proportion with correct connectivity from 76.9% to 92.3%. Linking structures to diagnostic resonances can guide forensic identification and support early warning of emerging NPS.

## Setup

The abstract reports results from the full research platform. This repository provides the core training and inference code for use with your own data, candidate libraries and model weights.

Use Python 3.12 and run the commands from the repository root.

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 numpy scipy rdkit scikit-learn
```

The commands below use the [PRISM](https://doi.org/10.5281/zenodo.23600371) source tree (`PRISM/spect2mol/model.py`), its vocabulary and checkpoint, and the [NMRTrans](https://doi.org/10.1145/3770855.3818935) C–H–Formula checkpoint.

Place PRISM’s `spec2mol_best.pt` in `pretrained/` and extract the model weights, configuration and tokenizer for retrieval.

```bash
python - <<'PY'
import torch

ckpt = torch.load("pretrained/spec2mol_best.pt", map_location="cpu", weights_only=True)
torch.save({k: ckpt[k] for k in ("model", "cfg", "tokenizer")}, "pretrained/spec2mol_inference.pt")
PY
```

## Inputs

| Input | Format | Contents |
| --- | --- | --- |
| Query | JSON | A molecular `formula`, proton peaks (`H`) and carbon shifts in ppm (`C`) |
| Training and validation | JSONL | One query with its `smiles` per line |
| Candidate library | JSONL | `formula` and `smiles`, plus `H` and `C` when available |
| Shift model training | SDF | nmrshiftdb2 records with atom-level assignments |

Each proton peak uses `ppm` or `range_ppm` and an `integral`. Optional fields are `multiplicity` and `J_hz`.

## Training

```bash
python shifts.py --sdf data/assigned.sdf --output models/shifts

python retrieval.py train --prism PRISM --vocab pretrained/vocab \
  --base pretrained/spec2mol_inference.pt --simulated data/retrieval_sim.jsonl \
  --train data/retrieval_train.jsonl --valid data/retrieval_valid.jsonl \
  --library data/library.jsonl --output models/retrieval.pt

python generator.py train --pretrained pretrained/nmrtrans-c-h-nmr-formula.ckpt \
  --train data/generator_train.jsonl --valid data/generator_valid.jsonl \
  --simulated data/targeted.jsonl --output models/generator.pt
```

For targeted retraining, use `sampling.py` to select pyrrolidine-containing structures and supply their simulated peak lists in `data/targeted.jsonl`. Omit `--simulated` from the generator command for baseline training.

## Inference

```bash
python predict.py --query data/query.json --library data/library.jsonl \
  --prism PRISM --shifts models/shifts --retrieval models/retrieval.pt \
  --generator models/generator.pt > predictions.json
```

The output lists up to ten ranked SMILES with source ranks and spectral match scores.

For calibrated spectral matching, add `--calibration models/calibration.json` to the command above, using the JSON file produced by `matching.py`.
