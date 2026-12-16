"""Validated RF-DETR fine-tuning entry point; default is preflight only."""

import argparse, json
from pathlib import Path
from basketball_ai.training_data import validate_training_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--train", action="store_true")
    a = p.parse_args()
    if not (a.dataset / "reviewed_manifest.json").is_file():
        p.error(
            "Training blocked: reviewed labels, disjoint split folders and reviewed_manifest.json are required. Model proposals are not approved labels."
        )
    if a.epochs < 1 or not a.weights.is_file():
        raise ValueError("Valid local checkpoint and positive epochs required")
    summary = validate_training_dataset(a.dataset)
    print(json.dumps({"dataset_validated": summary, "training_requested": a.train}))
    if not a.train:
        return
    if a.output.exists():
        raise FileExistsError("Choose a new training run")
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights=str(a.weights), num_classes=10, device="cuda")
    model.train(
        dataset_dir=str(a.dataset),
        output_dir=str(a.output),
        epochs=a.epochs,
        batch_size=1,
        grad_accum_steps=8,
        num_workers=0,
        tensorboard=False,
        wandb=False,
    )


if __name__ == "__main__":
    main()
