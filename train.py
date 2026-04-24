"""Root entrypoint for model training."""

from src.train import Trainer
from config.config import Config


def main() -> None:
    cfg = Config()
    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
