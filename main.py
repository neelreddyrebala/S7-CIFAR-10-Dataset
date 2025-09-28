import argparse
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR
from torchinfo import summary as torchinfo_summary

from config import CFG
from model import Net, count_parameters, compute_receptive_field
from data import get_loaders
from engine import train_one_epoch, evaluate
from utils import set_seed, prepare_dirs, get_logger

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=CFG.epochs)
    ap.add_argument("--batch-size", type=int, default=CFG.batch_size)
    ap.add_argument("--max-lr", type=float, default=CFG.max_lr)
    ap.add_argument("--weight-decay", type=float, default=CFG.weight_decay)
    ap.add_argument("--momentum", type=float, default=CFG.momentum)
    ap.add_argument("--num-workers", type=int, default=CFG.num_workers)
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(CFG.seed)
    prepare_dirs(CFG.log_dir, CFG.out_dir)
    logger = get_logger(CFG.log_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Data
    train_loader, test_loader = get_loaders(CFG.data_dir, args.batch_size, args.num_workers)

    # Model
    model = Net(num_classes=10, dropout=0.0).to(device)
    params = count_parameters(model)
    rf, jump, details = compute_receptive_field(model)

    logger.info(f"Total Trainable Params: {params}")
    logger.info(f"Approx Receptive Field: {rf} (must be > 44) | final jump: {jump}")
    if CFG.print_summary:
        try:
            s = torchinfo_summary(model, input_size=(1,3,32,32), verbose=0)
            logger.info(str(s))
        except Exception as e:
            logger.info(f"[torchinfo failed] {e}")

    # Optim & Sched
    optimizer = SGD(model.parameters(), lr=args.max_lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    total_steps = args.epochs * len(train_loader)
    scheduler = OneCycleLR(optimizer, max_lr=args.max_lr, total_steps=total_steps, pct_start=0.2, anneal_strategy='cos', div_factor=10.0, final_div_factor=50.0)

    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    logger.info("Epoch, LR, TrainLoss, TrainAcc, ValLoss, ValAcc")
    step_count = 0
    for epoch in range(1, args.epochs + 1):
        # record current LR (from scheduler)
        for pg in optimizer.param_groups:
            current_lr = pg["lr"]
            break

        tr_loss, tr_acc = train_one_epoch(model, device, train_loader, optimizer, scheduler, criterion)
        val_loss, val_acc = evaluate(model, device, test_loader, criterion)

        logger.info(f"{epoch:03d}, {current_lr:.6f}, {tr_loss:.4f}, {tr_acc:.2f}, {val_loss:.4f}, {val_acc:.2f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{CFG.out_dir}/best_model_acc_{best_acc:.2f}.pth")

    logger.info(f"Best Val Acc: {best_acc:.2f}")

if __name__ == "__main__":
    main()
