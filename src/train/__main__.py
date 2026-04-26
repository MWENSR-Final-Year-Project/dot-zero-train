from config.config import load_config
from config.logging import setup_logging
from train.trainer import Trainer


def main() -> None:
    cfg = load_config()
    setup_logging(cfg.log_level)
    Trainer(cfg).run()


if __name__ == "__main__":
    main()
