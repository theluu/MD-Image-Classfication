"""Training / evaluation loops."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import MetricTracker


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_names: list[str],
    scaler: torch.cuda.amp.GradScaler | None = None,
    grad_clip: float | None = None,
    desc: str = "train",
    channels_last: bool = False,
    ema=None,
) -> dict:
    model.train()
    tracker = MetricTracker(class_names)
    use_amp = scaler is not None and scaler.is_enabled()
    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            logits = model(images)
            loss = loss_fn(logits, labels)
        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        if ema is not None:
            ema.update(model)
        tracker.update(logits, labels, loss.item())
    return tracker.compute()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module | None,
    device: torch.device,
    class_names: list[str],
    amp: bool = False,
    desc: str = "eval",
    return_tracker: bool = False,
    channels_last: bool = False,
):
    model.eval()
    tracker = MetricTracker(class_names)
    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(images)
            loss = loss_fn(logits, labels).item() if loss_fn is not None else None
        tracker.update(logits, labels, loss)
    metrics = tracker.compute()
    return (metrics, tracker) if return_tracker else metrics
