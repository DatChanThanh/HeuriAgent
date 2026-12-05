# HeuriAgent

## 1. Environment

### Requirements

- Python 3.11 or later
- PyTorch and Torchvision
- CUDA-compatible GPU (recommended for training)
- LM Studio with 
DeepSeek-Coder-V2-Lite-Instruct

### Installation

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Local LLM Configuration

Load DeepSeek-Coder-V2-Lite-Instruct in LM Studio and start the local API server:

```text
http://localhost:1234/v1
```

Configure the corresponding model identifier and API settings in `configs/default.json`.

Verify the connection:

```bash
python check_llm.py --probe
```

## 2. Dataset and Training

### Dataset

The dataset consists of 384,000 SPWVD spectrograms from 12 radar and communication waveform classes. The SNR ranges from −5 dB to 30 dB with an interval of 5 dB.

The dataset is divided into training, validation, and test sets with a ratio of 60:20:20.

The dataset is available for download via
[Google Drive](https://drive.google.com/file/d/1j0FGvQ-k3J1dLoVDFbwTvmfJ-Oxu56z2/view?usp=sharing).
Please report any issues with dataset access.

| Dataset | Samples | Ratio |
|---|---:|---:|
| Training | 230,400 | 60% |
| Validation | 76,800 | 20% |
| Test | 76,800 | 20% |
| Total | 384,000 | 100% |

### Dataset Configuration

Specify the dataset paths in `configs/dataset.yaml`:

```yaml
data:
  train: "/path/to/dataset/train"
  validation: "/path/to/dataset/validation"
  test: "/path/to/dataset/test"
```

Each subset contains the corresponding waveform class directories. All input spectrograms are resized to 224 × 224 pixels.

### Training Configuration

| Parameter | Setting |
|---|---|
| Backbone | MobileNetV2 |
| Input size | 224 × 224 × 3 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 60 |
| Early stopping patience | 10 |
| Checkpoint selection | Validation loss |

### Training

Run the following command from the project root:

```bash
python train.py \
  --train "/path/to/dataset/train" \
  --validation "/path/to/dataset/validation" \
  --test "/path/to/dataset/test" \
  --checkpoint checkpoints/mobilenetv2.pt
```

The trained MobileNetV2 is frozen during heuristic evolution. The validation set is used for candidate evaluation and selection, while the test set is reserved for final performance evaluation.

## 3. MATLAB Dataset Generator

The MATLAB source code for radar and communication waveform generation is available in:

```text
dataset_generator/
```

The provided MATLAB scripts support waveform generation, channel simulation, noise injection, and time–frequency representation using the Smoothed Pseudo Wigner–Ville Distribution (SPWVD).

The generated spectrograms are exported as 224 × 224 images for waveform classification.

The original MATLAB generation scripts are retained for dataset reproducibility.




For any questions, technical issues, or further discussions,
please contact [Thanh-Dat Tran](https://github.com/DatChanThanh)
via email at [trandatt21@gmail.com](mailto:trandatt21@gmail.com).
