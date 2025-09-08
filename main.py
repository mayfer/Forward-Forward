import time
from collections import defaultdict
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src import utils


def train(opt, model, optimizer):
    start_time = time.time()
    train_loader = utils.get_data(opt, "train")
    num_steps_per_epoch = len(train_loader)
    last_epoch_results = None

    for epoch in range(opt.training.epochs):
        # If the model exposes epoch (for any schedules), set it.
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)

        train_results = defaultdict(float)
        optimizer = utils.update_learning_rate(optimizer, opt, epoch)

        for inputs, labels in train_loader:
            inputs, labels = utils.preprocess_inputs(opt, inputs, labels)

            optimizer.zero_grad()

            scalar_outputs = model(inputs, labels)
            scalar_outputs["Loss"].backward()

            optimizer.step()

            train_results = utils.log_results(
                train_results, scalar_outputs, num_steps_per_epoch
            )

        last_epoch_results = train_results  # keep the most recent aggregate
        utils.print_results("train", time.time() - start_time, train_results, epoch)
        start_time = time.time()

        # Optional periodic val
        if epoch % opt.training.val_idx == 0 and opt.training.val_idx != -1:
            _ = validate_or_test(opt, model, "val", epoch=epoch)

    return model, last_epoch_results


def validate_or_test(opt, model, partition, epoch=None):
    test_time = time.time()
    test_results = defaultdict(float)

    data_loader = utils.get_data(opt, partition)
    num_steps_per_epoch = len(data_loader)

    model.eval()
    print(partition)
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = utils.preprocess_inputs(opt, inputs, labels)

            scalar_outputs = model.forward_downstream_classification_model(
                inputs, labels
            )
            test_results = utils.log_results(
                test_results, scalar_outputs, num_steps_per_epoch
            )

    utils.print_results(partition, time.time() - test_time, test_results, epoch=epoch)
    model.train()
    return test_results


def _save_checkpoint(path: Path, model, optimizer, epoch: int, train_metrics=None, val_metrics=None, opt: DictConfig = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_metrics": dict(train_metrics) if train_metrics is not None else None,
        "val_metrics": dict(val_metrics) if val_metrics is not None else None,
        "opt": OmegaConf.to_container(opt, resolve=True) if opt is not None else None,
    }
    torch.save(payload, str(path))
    print(f"[info] Saved checkpoint to {path}")


@hydra.main(config_path=".", config_name="config", version_base=None)
def my_main(opt: DictConfig) -> None:
    opt = utils.parse_args(opt)
    model, optimizer = utils.get_model_and_optimizer(opt)

    # Train
    model, last_train_metrics = train(opt, model, optimizer)

    # Save "last" checkpoint right after training
    ckpt_dir = Path("checkpoints")
    _save_checkpoint(
        ckpt_dir / "last.pt",
        model,
        optimizer,
        epoch=opt.training.epochs - 1,
        train_metrics=last_train_metrics,
        opt=opt,
    )

    # Final validation (if you keep val_idx = -1, this is the only val)
    val_metrics = validate_or_test(opt, model, "val")

    # Save a separate checkpoint annotated with val metrics
    _save_checkpoint(
        ckpt_dir / "val.pt",
        model,
        optimizer,
        epoch=opt.training.epochs - 1,
        train_metrics=last_train_metrics,
        val_metrics=val_metrics,
        opt=opt,
    )

    if opt.training.final_test:
        _ = validate_or_test(opt, model, "test")


if __name__ == "__main__":
    my_main()