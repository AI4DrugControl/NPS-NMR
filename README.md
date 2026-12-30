# NPS-NMR

NPS-NMR ranks candidate structures for new psychoactive substances using a molecular formula and ¹H and ¹³C NMR peak lists. It combines spectral and structural library searches with independent *de novo* generation. Diagnostic signals help distinguish isomers, while expert feedback guides targeted sampling and retraining with simulated spectra.

## Setup

Use Python 3.12 and run the commands from the repository root.

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 numpy scipy rdkit scikit-learn
```

This repository contains code only. Supply your own data, candidate libraries and weights. The commands below use the [PRISM](https://doi.org/10.5281/zenodo.23600371) source tree (`PRISM/spect2mol/model.py`), its vocabulary and checkpoint, and the [NMRTrans](https://doi.org/10.1145/3770855.3818935) C–H–Formula checkpoint.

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
