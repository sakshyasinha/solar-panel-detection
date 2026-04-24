"""Root entrypoint for single-image prediction."""

import argparse

from config.config import Config
from src.predict import Predictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict solar panel class for an input image.")
    parser.add_argument("image", help="Path to the image file")
    args = parser.parse_args()

    cfg = Config()
    predictor = Predictor(cfg)
    result = predictor.predict(args.image)
    print(result)


if __name__ == "__main__":
    main()
