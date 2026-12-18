"""Train Kerl: python train.py [+experiment=<preset>] [key=value ...]."""

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="./config", config_name="main")
def main(cfg: DictConfig):
    from agents.kerl.main import main as kerl_main

    kerl_main(cfg)


if __name__ == "__main__":
    main()
