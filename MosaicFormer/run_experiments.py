"""Run a small fair comparison: full-attention GPT, MosaicFormer, and ablations.

Example:
python run_experiments.py --data_path ../the-verdict.txt --epochs 10
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import tiktoken

from baseline import GPTModel
from data import create_dataloader, split_token_ids
from model import MosaicFormerModel, make_mosaic_config
from train_utils import train_model


def run_one_experiment(name, model, train_loader, val_loader, device, args):
    print(f"\n{'=' * 18} {name} {'=' * 18}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    results = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        args.epochs,
        args.eval_freq,
        args.eval_iter,
    )
    results["model"] = name
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--eval_freq", type=int, default=5)
    parser.add_argument("--eval_iter", type=int, default=3)
    parser.add_argument("--output_csv", default="mosaicformer_experiment_results.csv")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text_data = Path(args.data_path).read_text(encoding="utf-8")
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(text_data)
    cfg = make_mosaic_config(tokenizer.n_vocab)
    train_ids, val_ids = split_token_ids(token_ids)
    train_loader = create_dataloader(train_ids, cfg["context_length"], cfg["context_length"], args.batch_size, True, True)
    val_loader = create_dataloader(val_ids, cfg["context_length"], cfg["context_length"], args.batch_size, False, True)

    baseline_cfg = cfg.copy()
    experiments = [
        ("Baseline GPT full attention", GPTModel(baseline_cfg).to(device)),
        ("MosaicFormer local only", MosaicFormerModel(make_mosaic_config(tokenizer.n_vocab, use_memory=False)).to(device)),
        ("MosaicFormer memory no gate", MosaicFormerModel(make_mosaic_config(tokenizer.n_vocab, use_memory=True, use_gate=False)).to(device)),
        ("MosaicFormer full", MosaicFormerModel(make_mosaic_config(tokenizer.n_vocab, use_memory=True, use_gate=True)).to(device)),
    ]

    results = []
    for name, model in experiments:
        results.append(run_one_experiment(name, model, train_loader, val_loader, device, args))

    report = pd.DataFrame([
        {
            "Model": result["model"],
            "Parameters (M)": result["num_params"] / 1e6,
            "Validation Loss": result["final_val_loss"],
            "Perplexity": result["perplexity"],
            "Train Time (s)": result["elapsed_sec"],
            "Peak GPU Memory (GB)": result["peak_gpu_mem_gb"],
        }
        for result in results
    ])
    report.to_csv(args.output_csv, index=False)
    print("\nFinal comparison")
    print(report.to_string(index=False))
    print(f"\nSaved: {args.output_csv}")


if __name__ == "__main__":
    main()
