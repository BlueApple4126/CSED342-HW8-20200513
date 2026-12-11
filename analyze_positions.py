"""Compare validation perplexity by the number of input tokens available per prediction."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from data import BPE_DIR, ROOT, choose_device, load_checkpoint, load_split, seed_everything


BANDS = ((1, 8), (9, 32), (33, 128))


def evaluation_batches(tokens, block_size, batch_size):
    targets = tokens.numel() - 1
    full_end = targets - targets % block_size
    stride = batch_size * block_size
    for start in range(0, full_end, stride):
        end = min(start + stride, full_end)
        yield (tokens[start:end].reshape(-1, block_size),
               tokens[start + 1:end + 1].reshape(-1, block_size))
    if full_end < targets:
        yield tokens[full_end:-1].unsqueeze(0), tokens[full_end + 1:].unsqueeze(0)


@torch.inference_mode()
def position_losses(model, tokens, batch_size, device):
    """Return target counts and sums of token NLL for the three prefix bands."""
    if model.config.block_size != 128 or batch_size < 1 or tokens.ndim != 1 or tokens.numel() < 2:
        raise ValueError("Expected context 128, a positive batch size, and at least two validation tokens.")
    counts = [0] * len(BANDS)
    totals = [0.0] * len(BANDS)
    was_training = model.training
    model.eval()
    try:
        for x, y in evaluation_batches(tokens, model.config.block_size, batch_size):
            logits = model(x.to(device))
            loss = F.cross_entropy(logits.transpose(1, 2), y.to(device), reduction="none")
            for i, (first, last) in enumerate(BANDS):
                # The first target has one token of context, namely x[:, 0].
                band = loss[:, first - 1:last]
                counts[i] += band.numel()
                totals[i] += band.sum(dtype=torch.float64).item()
    finally:
        model.train(was_training)
    if sum(counts) != tokens.numel() - 1:
        raise AssertionError("Validation target count mismatch.")
    return counts, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path, default=[
        ROOT / "runs/baseline/best.pt", ROOT / "runs/refinement/best.pt"])
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device")
    args = parser.parse_args()
    device = choose_device(args.device)
    seed_everything(2026, 2)
    tokens = load_split(BPE_DIR, "val")
    print("checkpoint\tprefix_length\ttargets\tvalidation_ppl")
    for path in args.checkpoints:
        checkpoint, model = load_checkpoint(path, device)
        counts, totals = position_losses(model, tokens, checkpoint["train_config"]["eval_batch_size"], device)
        labels = [f"{first}-{last}" for first, last in BANDS] + ["all"]
        for label, count, total in zip(labels, counts + [sum(counts)], totals + [sum(totals)]):
            ppl = f"{math.exp(total / count):.6f}" if count else "N/A"
            print(f"{path}\t{label}\t{count}\t{ppl}")


if __name__ == "__main__":
    main()
