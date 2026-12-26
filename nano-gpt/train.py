"""Train the GPT and save the checkpoint, loss log and a text sample."""
import argparse
import csv
import os

import torch

from data import HERE, get_batch, load_data
from model import CONFIG, GPT


@torch.no_grad()
def estimate_loss(model, splits, batch_size, iters, device):
    model.eval()
    losses = []
    for ids in splits:
        total = sum(model(*get_batch(ids, model.block_size, batch_size, device))[1].item()
                    for _ in range(iters))
        losses.append(total / iters)
    model.train()
    return losses


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=200)
    args = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, val_ids, stoi, itos = load_data()
    model = GPT(len(stoi), **CONFIG).to(device)
    print(f"Device: {device} | parameters: {sum(x.numel() for x in model.parameters()) / 1e6:.2f} M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    with open(os.path.join(HERE, "train_log.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "train_loss", "val_loss"])
        for step in range(args.steps):
            if step % args.eval_interval == 0 or step == args.steps - 1:
                tr, va = estimate_loss(model, (train_ids, val_ids), args.batch_size,
                                       args.eval_iters, device)
                print(f"step {step:5d} | train loss {tr:.4f} | val loss {va:.4f}", flush=True)
                log.writerow([step, f"{tr:.4f}", f"{va:.4f}"])
                f.flush()
            _, loss = model(*get_batch(train_ids, model.block_size, args.batch_size, device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    torch.save({"model": model.state_dict(), "stoi": stoi, "config": CONFIG},
               os.path.join(HERE, "model.pth"))
    print("Saved model.pth")


if __name__ == "__main__":
    main()
