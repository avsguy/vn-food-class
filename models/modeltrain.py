import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)
import matplotlib.pyplot as plt


# ============================================================
# MODELS


YOLO_MODELS = "yolo26n-cls"

TORCHVISION_MODELS = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "convnext_tiny"
]

ALL_MODELS = [YOLO_MODELS] + TORCHVISION_MODELS


# ============================================================
# SEED


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# TORCHVISION MODELS

def build_model(name, num_classes):

    if name == "resnet50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )
        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features,
            num_classes
        )

    elif name == "densenet121":
        model = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT
        )
        model.classifier = nn.Linear(
            model.classifier.in_features,
            num_classes
        )

    elif name == "convnext_tiny":
        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT
        )
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features,
            num_classes
        )

    else:
        raise ValueError(f"Unsupported model: {name}")

    return model


# ============================================================
# YOLO TRAIN


def train_yolo(args, data):

    from ultralytics import YOLO

    print("\nStarting YOLO training...", flush=True)

    model = YOLO(args.model + ".pt")

    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=224,
        batch=args.batch_size,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        optimizer="AdamW",
        pretrained=True,
        amp=not args.no_amp,
        cache=False,
        project="runs/classify",
        name=f"{args.model}_food49",
        exist_ok=False,
        plots=True
    )

    best = Path(model.trainer.best)

    print("\nBest checkpoint:", best, flush=True)

    if args.skip_test:
        print("Test evaluation skipped.", flush=True)
    else:
        test_model = YOLO(str(best))

        metrics = test_model.val(
            data=str(data),
            split="test",
            imgsz=224,
            batch=args.batch_size,
            workers=args.workers,
            device=args.device
        )

        print("\nYOLO test evaluation completed.")
        print("Test metrics:", metrics, flush=True)


# ============================================================
# TORCHVISION TRAIN


def train_torchvision(args, data):

    seed_all(args.seed)

    if not torch.cuda.is_available() and args.device != "cpu":
        raise RuntimeError(
            "CUDA is unavailable. Use --device cpu or check your GPU setup."
        )

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(device.index))

    print("Device:", device, flush=True)

    # Output directories
    out = Path("results") / args.model
    out.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    # Image transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(
            brightness=0.12,
            contrast=0.12,
            saturation=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # Load datasets
    train = datasets.ImageFolder(
        data / "train",
        transform=train_transform
    )

    val = datasets.ImageFolder(
        data / "val",
        transform=eval_transform
    )

    test = None

    if not args.skip_test:
        test = datasets.ImageFolder(
            data / "test",
            transform=eval_transform
        )

    # Verify class mappings
    datasets_to_check = [("val", val)]

    if test is not None:
        datasets_to_check.append(("test", test))

    for label, ds in datasets_to_check:
        if ds.class_to_idx != train.class_to_idx:
            raise ValueError(
                f"{label} class folders/mapping differ from train."
            )

    classes = train.classes

    if len(classes) != 49:
        print(
            "WARNING: Expected 49 classes, found",
            len(classes)
        )

    with open(
        out / "class_to_idx.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            train.class_to_idx,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("Number of classes:", len(classes))
    print("Training images:", len(train))
    print("Validation images:", len(val))
    print("Test images:", len(test))

    # DataLoaders
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda"
    }

    train_loader = DataLoader(
        train,
        shuffle=True,
        **loader_args
    )

    val_loader = DataLoader(
        val,
        shuffle=False,
        **loader_args
    )

    test_loader = None

    if test is not None:
        test_loader = DataLoader(
            test,
            shuffle=False,
            **loader_args
        )

    # Initialize model
    model = build_model(
        args.model,
        len(classes)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.3,
        patience=2
    )

    amp = (
        not args.no_amp
        and device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_loss = float("inf")
    best_state = None
    stale = 0

    # ========================================================
    # TRAIN LOOP

    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for x, y in train_loader:

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp
            ):
                logits = model(x)
                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * y.size(0)
            correct += (
                logits.argmax(1) == y
            ).sum().item()

            total += y.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # ====================================================
        # VALIDATION

        model.eval()

        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=amp
                ):
                    logits = model(x)
                    loss = loss_fn(logits, y)

                total_loss += loss.item() * y.size(0)

                correct += (
                    logits.argmax(1) == y
                ).sum().item()

                total += y.size(0)

        val_loss = total_loss / total
        val_acc = correct / total

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train loss={train_loss:.4f} "
            f"acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} "
            f"acc={val_acc:.4f}",
            flush=True
        )

        # Save best checkpoint based on validation loss
        if val_loss < best_loss:

            best_loss = val_loss
            stale = 0

            best_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "model": best_state,
                    "model_name": args.model,
                    "classes": classes,
                    "class_to_idx": train.class_to_idx
                },
                checkpoint_dir / f"{args.model}_best.pth"
            )

        else:

            stale += 1

            if stale >= args.patience:
                print("Early stopping.", flush=True)
                break

    training_seconds = time.perf_counter() - training_start

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)

    # Save training history
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ========================================================
    # FINAL TEST EVALUATION

    if args.skip_test:

        print("\nTest evaluation skipped.", flush=True)

    else:

        print("\nEvaluating best checkpoint on test set...", flush=True)

        model.eval()

        y_true = []
        y_pred = []

        test_start = time.perf_counter()

        with torch.no_grad():

            for x, y in test_loader:

                x = x.to(device, non_blocking=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=amp
                ):
                    predictions = (
                        model(x).argmax(1).cpu().tolist()
                    )

                y_pred.extend(predictions)
                y_true.extend(y.tolist())

        test_seconds = time.perf_counter() - test_start

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0
        )

        metrics = {
            "model": args.model,
            "test_accuracy": accuracy_score(y_true, y_pred),
            "test_macro_f1": f1_score(
                y_true, y_pred, average="macro"
            ),
            "test_weighted_f1": f1_score(
                y_true, y_pred, average="weighted"
            ),
            "epochs_completed": len(history["train_loss"]),
            "training_seconds": round(training_seconds, 1),
            "test_seconds": round(test_seconds, 1)
        }

        with open(out / "test_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        with open(
            out / "classification_report.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        np.savetxt(
            out / "confusion_matrix.csv",
            confusion_matrix(y_true, y_pred),
            fmt="%d",
            delimiter=","
        )

        print("\nTEST RESULTS:", metrics, flush=True)


    # ========================================================
    # SAVE TRAINING CURVES

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train")
    plt.plot(history["val_loss"], label="Validation")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train")
    plt.plot(history["val_acc"], label="Validation")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()

    plt.savefig(out / "training_curves.png", dpi=150)
    plt.close()

    print("\nResults saved to:", out.resolve(), flush=True)
    print("Training completed successfully!", flush=True)


# ============================================================
# MAIN


def main():

    parser = argparse.ArgumentParser(
        description="Vietnamese Food Classification"
    )

    parser.add_argument(
        "--model",
        default=YOLO_MODELS,
        choices=ALL_MODELS
    )

    parser.add_argument("--data", default="dataset")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--skip-test", action="store_true", help="Skip final test-set evaluation")
    args = parser.parse_args()

    data = Path(args.data).resolve()

    # Verify dataset folders
    splits = ["train", "val"]

    if not args.skip_test:
        splits.append("test")

    for split in splits:
        if not (data / split).is_dir():
            raise FileNotFoundError(data / split)

    print("\n===================================")
    print("VIETNAMESE FOOD CLASSIFICATION")
    print("===================================")
    print("Model:", args.model)
    print("Dataset:", data)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("===================================\n")

    if args.model in YOLO_MODELS:
        train_yolo(args, data)

    else:
        train_torchvision(args, data)


if __name__ == "__main__":
    main()




if __name__ == "__main__":
    main()

