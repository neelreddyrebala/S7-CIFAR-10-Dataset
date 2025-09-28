from dataclasses import dataclass

@dataclass
class CFG:
    seed: int = 42
    epochs: int = 30
    batch_size: int = 128
    max_lr: float = 0.03           # OneCycleLR peak LR
    weight_decay: float = 1e-4
    momentum: float = 0.9
    num_workers: int = 2           # Windows-friendly
    data_dir: str = "./data"
    log_dir: str = "./logs"
    out_dir: str = "./outputs"
    print_summary: bool = True
    use_amp: bool = False          # keep simple; flip to True if you like
