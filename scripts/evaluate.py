#!/usr/bin/env python3
import argparse
import os
import sys
import torch

# Allow running scripts without installing the package
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rdpnet.data import make_dataloaders
from rdpnet.eval import evaluate
from rdpnet.models.rdpnet import RDPNet


def main():
    p = argparse.ArgumentParser(description="Evaluate RDPNet on the test split")
    p.add_argument("--data", default="Wafer_Map_Datasets.npz", help="Path to dataset .npz")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--ckpt", required=True, help="Path to model checkpoint .mdl")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-dpm", action="store_true", help="Use this for checkpoints trained with --no-dpm")
    p.add_argument("--decode", action="store_true", help="Predict only label combinations seen in training (my novelty)")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loader, _, test_loader = make_dataloaders(args.data, batch_size=args.batch_size)

    valid_sets = None
    if args.decode:
        # the real label combinations, read from the training split only (38 in MixedWM38)
        train_labels = train_loader.dataset.dataset.tensors[1][train_loader.dataset.indices]
        valid_sets = torch.unique(train_labels, dim=0).to(device)
        print(f"Decoding over {len(valid_sets)} valid label sets")

    model = RDPNet(output_dim=8, in_channels=1, apply_sigmoid=False, use_dpm=not args.no_dpm).to(device)  # outputs logits
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    acc, details = evaluate(
        model,
        test_loader,
        device=device,
        threshold=args.threshold,
        return_details=True,
        from_logits=True,
        use_amp=False,  # the final test numbers are always computed in full precision
        valid_sets=valid_sets,
    )
    print(f"Test acc (mean over C1..C38): {acc:.6f}")
    print(f"Precision mean: {details['precision_mean']:.3f}")
    print(f"Recall mean:    {details['recall_mean']:.3f}")
    print(f"F1 mean:        {details['f1_mean']:.3f}")
    print(f"Impossible label sets predicted: {details['impossible']} of {details['total']} maps")

    # accuracy by group, as in the paper's Table 3: normal, single defects, then 2-, 3- and 4-defect mixtures
    groups = {"normal": [1], "single": range(2, 10), "2-mix": range(10, 23), "3-mix": range(23, 35), "4-mix": range(35, 39)}
    for group, classes in groups.items():
        accs = [details["per_class_accuracy"][f"C{i}"] for i in classes]
        print(f"  {group:6s} accuracy: {100 * sum(accs) / len(accs):.2f}")


if __name__ == "__main__":
    main()
