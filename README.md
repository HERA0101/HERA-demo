# HERA

HERA is a parameter-efficient fine-tuning method that represents each weight
update with fixed input bases, trainable output bases, and trainable spectral
coefficients. The bases use compact Kronecker-structured orthogonal factors,
while an entropy-based objective encourages the spectral coefficients to use
more update directions.

## Project Structure

```text
HERA-main/
├── config/
│   └── hera.yaml
├── hera/
│   ├── __init__.py
│   └── hera.py
├── utils/
├── dataset/
├── train_llm.py
└── requirements.txt
```

## Installation

Python 3.10 is recommended. Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Configuration

The default configuration is located at `config/hera.yaml`. Important options
include:

- `model`: model name or local model directory.
- `data_path`: training dataset path.
- `output_dir`: directory for logs, checkpoints, and evaluation results.
- `lora_config.rank`: Kronecker factor size \(k\).
- `lora_config.target_modules`: projection identifiers. Use any combination of
  `q`, `k`, `v`, `o`, `u`, `d`, and `g`.
- `train_config.effective_rank_loss_weight`: effective-rank regularization
  coefficient.
- `train_config.effective_rank_loss_warmup_steps`: number of optimizer steps
  before enabling effective-rank regularization.
- `test_config.test_dataset_ids`: comma-separated evaluation dataset indices,
  or an empty string to evaluate every dataset in the selected group.

Command-line values can override existing YAML fields:

```bash
python train_llm.py -f config/hera.yaml \
  --train_config.lr=0.003 \
  --train_config.effective_rank_loss_weight=0.1
```

## Training

Run training with:

```bash
python train_llm.py -f config/hera.yaml
```

## HERA API

The main implementation is available from the `hera` package:

```python
from hera import (
    HeraLayer,
    HeraLinear,
    replace_hera_linear,
    merge_hera_model,
    hera_effective_rank_score,
    collect_hera_effective_ranks,
)
```

`replace_hera_linear` converts the selected PEFT linear layers into HERA
layers. `merge_hera_model` materializes and merges the learned update for
inference.
