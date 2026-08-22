"""Run fair comparisons: full-attention GPT, MosaicFormer, and ablations.

Copyright (c) 2026 Bharat Gusaiwal. All rights reserved.

Example:
python run_experiments.py --data_path ../the-verdict.txt --epochs 10
python run_experiments.py --data_path ../the-verdict.txt --run_recall
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import tiktoken

from baseline import GPTModel, find_parameter_matched_baseline_config
from data import create_dataloader, make_needle_recall_data, split_token_ids
from model import MosaicFormerModel, make_mosaic_config
from train_utils import count_parameters, run_needle_recall_comparison, train_model


PROJECT_DIR = Path(__file__).resolve().parent
RESULT_DIR = PROJECT_DIR / "RESULT"


def timestamped_result_path(path_text, run_timestamp):
    path = Path(path_text)
    if path.is_absolute():
        base_path = path
    else:
        base_path = RESULT_DIR / path

    suffix = base_path.suffix or ".csv"
    stem = base_path.stem
    candidate = base_path.with_name(f"{stem}_{run_timestamp}{suffix}")
    counter = 1
    while candidate.exists():
        candidate = base_path.with_name(f"{stem}_{run_timestamp}_{counter}{suffix}")
        counter += 1
    return candidate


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
    parser.add_argument("--config_size", choices=["small", "gpt2"], default="small")
    parser.add_argument("--run_recall", action="store_true")
    parser.add_argument("--recall_epochs", type=int, default=20)
    parser.add_argument("--recall_examples", type=int, default=256)
    parser.add_argument("--recall_batch_size", type=int, default=32)
    parser.add_argument("--recall_output_csv", default="needle_recall_results.csv")
    args = parser.parse_args()
    RESULT_DIR.mkdir(exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = timestamped_result_path(args.output_csv, run_timestamp)
    recall_output_csv = timestamped_result_path(args.recall_output_csv, run_timestamp)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text_data = Path(args.data_path).read_text(encoding="utf-8")
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(text_data, allowed_special={"<|endoftext|>"})
    cfg = make_mosaic_config(tokenizer.n_vocab, size=args.config_size)
    train_ids, val_ids = split_token_ids(token_ids)
    train_loader = create_dataloader(train_ids, cfg["context_length"], cfg["context_length"], args.batch_size, True, True)
    val_loader = create_dataloader(val_ids, cfg["context_length"], cfg["context_length"], args.batch_size, False, True)

    full_mosaic_cfg = cfg.copy()
    full_mosaic_cfg["use_memory"] = True
    full_mosaic_cfg["use_gate"] = True
    full_mosaic_params = count_parameters(MosaicFormerModel(full_mosaic_cfg))

    matched_baseline_cfg = find_parameter_matched_baseline_config(
        cfg,
        target_params=full_mosaic_params,
        max_emb_dim=max(512, cfg["emb_dim"] * 2),
    )
    matched_baseline_params = matched_baseline_cfg["matched_param_count"]
    matched_gap = matched_baseline_cfg["matched_param_gap_ratio"]
    print(
        "Parameter-matched baseline: "
        f"{matched_baseline_params / 1e6:.2f}M params "
        f"({matched_gap * 100:.2f}% gap vs full MosaicFormer)"
    )

    experiments = [
        ("Baseline GPT same width", GPTModel(cfg.copy()).to(device)),
        ("Baseline GPT parameter matched", GPTModel(matched_baseline_cfg).to(device)),
        ("MosaicFormer local only", MosaicFormerModel(make_mosaic_config(tokenizer.n_vocab, use_memory=False, size=args.config_size)).to(device)),
        ("MosaicFormer memory no gate", MosaicFormerModel(make_mosaic_config(tokenizer.n_vocab, use_memory=True, use_gate=False, size=args.config_size)).to(device)),
        ("MosaicFormer full", MosaicFormerModel(full_mosaic_cfg).to(device)),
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
    report.to_csv(output_csv, index=False)
    print("\nFinal comparison")
    print(report.to_string(index=False))
    print(f"\nSaved: {output_csv}")

    if args.run_recall:
        recall_inputs, recall_targets = make_needle_recall_data(
            args.recall_examples,
            cfg["context_length"],
            vocab_size=128,
        )
        recall_cfg = make_mosaic_config(vocab_size=128, size=args.config_size)
        recall_baseline_cfg = find_parameter_matched_baseline_config(
            recall_cfg,
            target_params=count_parameters(MosaicFormerModel(recall_cfg)),
            max_emb_dim=max(512, recall_cfg["emb_dim"] * 2),
        )

        torch.manual_seed(42)
        recall_baseline = GPTModel(recall_baseline_cfg).to(device)
        torch.manual_seed(42)
        recall_mosaic = MosaicFormerModel(recall_cfg).to(device)
        recall_results = run_needle_recall_comparison(
            recall_baseline,
            recall_mosaic,
            recall_inputs,
            recall_targets,
            device,
            num_epochs=args.recall_epochs,
            batch_size=args.recall_batch_size,
            learning_rate=args.learning_rate,
        )
        recall_report = pd.DataFrame([
            {"Model": "Baseline GPT parameter matched", "Recall Accuracy": recall_results["baseline_accuracy"]},
            {"Model": "MosaicFormer full", "Recall Accuracy": recall_results["mosaic_accuracy"]},
        ])
        recall_report.to_csv(recall_output_csv, index=False)
        print("\nNeedle recall results")
        print(recall_report.to_string(index=False))
        print(f"\nSaved: {recall_output_csv}")


if __name__ == "__main__":
    main()
