# Medical Flashcard AI

Fine-tuned Gemma-2-2B on medical flashcards for board exam preparation.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Train:
```bash
python train.py
```

Inference:
```bash
python inference.py
```

## Project Structure
```
medical-flashcard/
├── config.py        hyperparameters and constants
├── dataset.py       dataset loading and formatting
├── model.py         model and LoRA setup
├── train.py         training entry point
├── inference.py     inference entry point
└── outputs/         saved model weights
```

## Model

- Base: unsloth/gemma-2-2b-bnb-4bit
- Dataset: medalpaca/medical_meadow_medical_flashcards
- Method: QLoRA r=16 alpha=32
- Training: 500 steps lr=2e-4
