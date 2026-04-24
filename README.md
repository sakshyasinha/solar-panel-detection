# Solar Panel Fault Detection using CNN-VGG19

A deep learning project for detecting and classifying solar panel faults using transfer learning with VGG19 architecture.

## Project Overview

This project uses a pre-trained VGG19 model with transfer learning to classify solar panel conditions into 6 categories:

- **Bird-drop** - Bird droppings on panels
- **Clean** - Clean, functioning panels
- **Dusty** - Dust accumulation
- **Electrical-damage** - Electrical faults
- **Physical-Damage** - Physical damage or cracks
- **Snow-Covered** - Snow coverage

## Dataset

The project expects a dataset organized as follows:

```text
data/raw/
    Faulty_solar_panel/
        Bird-drop/
        Clean/
        Dusty/
        Electrical-damage/
        Physical-Damage/
        Snow-Covered/
```

## Project Structure

```text
solar-panel-detection/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── model.py                 # Model architecture
│   ├── train.py                 # Training pipeline
│   ├── predict.py               # Inference module
│   └── utils.py                 # Utility functions
├── notebooks/
│   ├── 01_exploration.ipynb     # EDA and data exploration
│   └── 02_training.ipynb        # Training notebook
├── config/
│   └── config.py                # Configuration parameters
├── data/
│   ├── raw/                     # Raw dataset
│   └── processed/               # Processed data
├── models/
│   └── vgg19_model.keras        # Trained model weights
├── tests/
│   └── test_*.py                # Unit tests
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

1. Clone the repository:

   ```bash
   cd c:\Users\KIIT0001\Desktop\projects\solar-panel-detection
   ```

1. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

```bash
python train.py
```

If `data/raw/` is empty, the pipeline first attempts to download `pythonafroz/solar-panel-images` via KaggleHub. If network/auth is unavailable, it falls back to a synthetic demo dataset for smoke testing.

### Web App

```bash
streamlit run app.py
```

Open the local Streamlit URL in your browser, upload an image, and the app will return the predicted fault class with confidence and class probabilities.

To avoid interpreter mismatches (`ModuleNotFoundError: tensorflow`), prefer one of these launchers:

- `run_app.bat` for CMD/PowerShell
- `bash run_app.sh` for Git Bash
- `.venv-tf/Scripts/python.exe -m streamlit run app.py` for explicit interpreter launch

### Prediction

```bash
python predict.py path/to/image.jpg
```

## Model Architecture

- **Base Model**: VGG19 (pre-trained on ImageNet)
- **Input Size**: 244x244 pixels
- **Feature Extraction**: Global Average Pooling
- **Classification Head**: Dense layers with dropout
- **Output**: 6 classes (solar panel conditions)

## Performance

Expected accuracy: ~81% on validation set

## Key Features

- ✅ Transfer learning with VGG19
- ✅ Data augmentation and preprocessing
- ✅ Modular and scalable architecture
- ✅ Early stopping and model checkpointing
- ✅ Confusion matrix and classification reports
- ✅ Jupyter notebooks for experimentation

## Requirements

- Python 3.8+
- TensorFlow 2.13+
- CUDA 11.8 (for GPU acceleration, optional)

## Author

Solar Panel Fault Detection Project

## License

MIT License
