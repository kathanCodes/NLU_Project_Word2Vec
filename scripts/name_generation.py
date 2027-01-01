"""Question 2: train the character-level name generators on TrainingNames.txt and evaluate them.

Trains the three submitted architectures and the two causal corrections, samples
500 names from each with the notebook's sampler, and writes
``results/names/results.json`` with both the submitted and the corrected metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from nlu.names import (
    MODELS,
    CharVocab,
    NameDataset,
    count_parameters,
    generate,
    generation_metrics,
    load_names,
    make_collate,
    submitted_metrics,
    train_model,
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", default="TrainingNames.txt")
    p.add_argument("--out", default="results/names")
    p.add_argument("--epochs", type=int, default=200, help="200 in the submitted run")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)  # the sampler and DataLoader use their own seeded generators
    device = "cuda" if torch.cuda.is_available() else "cpu"

    names = load_names(args.names)
    vocab = CharVocab.build(names)
    loader = DataLoader(
        NameDataset(names, vocab),
        batch_size=256,
        shuffle=True,
        collate_fn=make_collate(vocab.pad),
        generator=torch.Generator().manual_seed(args.seed),
    )
    training = {n.lower() for n in names}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"names": len(names), "vocab_size": len(vocab), "epochs": args.epochs, "device": device, "models": {}}

    for name in args.models:
        torch.manual_seed(args.seed)
        model = MODELS[name](len(vocab), 128, 256, 2, pad=vocab.pad)
        print(f"--- {name} ({count_parameters(model):,} parameters)", flush=True)
        t0 = time.time()
        losses = train_model(model, loader, len(vocab), vocab.pad, args.epochs, device=device, log_every=50)
        temperature = 1.0 if name.startswith("BLSTM") else 0.7  # as in the notebook
        samples = generate(model, vocab, args.samples, temperature=temperature, seed=args.seed, device=device)
        nov, div = submitted_metrics([s.lower() for s in samples], training)
        results["models"][name] = {
            "causal": model.causal,
            "parameters": count_parameters(model),
            "final_loss": round(losses[-1], 4),
            "train_seconds": round(time.time() - t0, 1),
            "temperature": temperature,
            "submitted_metrics": {"novelty": round(nov, 4), "diversity": round(div, 4)},
            "metrics": {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in asdict(generation_metrics(samples, names)).items()
            },
            "examples": samples[:15],
        }
        m = results["models"][name]["metrics"]
        print(
            f"    loss {losses[-1]:.4f} | novelty {m['novelty']:.1%} | diversity {m['diversity']:.1%} "
            f"| plausible {m['plausible']:.1%} | {samples[:6]}",
            flush=True,
        )

    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Written {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
