"""
Configuration module for Solar Panel Fault Detection project
"""

import os
from pathlib import Path


class Config:
    """Main configuration class"""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
    REPORTS_DIR = PROJECT_ROOT / "reports"
    
    # Create directories if they don't exist
    for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR, REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Dataset source and extraction paths
    DATA_ZIP_PATH = RAW_DATA_DIR / "solar.zip"
    EXTRACT_DIR = PROCESSED_DATA_DIR / "solar_extracted"
    DEMO_DATA_DIR = PROCESSED_DATA_DIR / "demo_dataset"

    # Optional Kaggle dataset auto-download
    AUTO_DOWNLOAD_KAGGLE_DATASET = True
    KAGGLE_DATASET_ID = "pythonafroz/solar-panel-images"
    KAGGLE_EXPECTED_SUBDIR = "Faulty_solar_panel"
    
    # Model parameters
    MODEL_NAME = "vgg19_model.keras"
    MODEL_PATH = MODELS_DIR / MODEL_NAME
    LEGACY_MODEL_PATH = MODELS_DIR / "vgg19_model.h5"
    MODEL_CANDIDATES = [MODEL_PATH, LEGACY_MODEL_PATH]
    
    # Image parameters
    IMG_HEIGHT = 244
    IMG_WIDTH = 244
    IMG_CHANNELS = 3
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 20
    INITIAL_EPOCHS = 10
    FINE_TUNE_EPOCHS = 10
    LEARNING_RATE = 0.001
    FINE_TUNE_LEARNING_RATE = 0.0001
    FINE_TUNE_AT_LAYER = 14
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1

    # Fallback behavior when no local dataset is found
    AUTO_CREATE_DEMO_DATASET = True
    DEMO_IMAGES_PER_CLASS = 24
    
    # Data augmentation
    USE_DATA_AUGMENTATION = True
    
    # Class names
    CLASS_NAMES = [
        'Bird-drop',
        'Clean',
        'Dusty',
        'Electrical-damage',
        'Physical-Damage',
        'Snow-Covered'
    ]
    
    NUM_CLASSES = len(CLASS_NAMES)
    
    # Callbacks
    EARLY_STOPPING_PATIENCE = 3
    EARLY_STOPPING_MIN_DELTA = 0.01
    
    # Random seed
    RANDOM_SEED = 42
    
    # GPU settings
    USE_GPU = True
    
    def __init__(self):
        """Initialize configuration"""
        self._set_random_seeds()
    
    @staticmethod
    def _set_random_seeds():
        """Set random seeds for reproducibility"""
        import os
        import random
        import numpy as np
        import tensorflow as tf
        
        seed = Config.RANDOM_SEED
        os.environ['PYTHONHASHSEED'] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
