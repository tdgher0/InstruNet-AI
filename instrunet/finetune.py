"""Adapt one instrument output using labeled recordings and a frozen backbone."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from .network import LABELS, load_classifier
from .training.clip_metrics import OperatingPointUnavailable, clip_predictions, fit_operating_points
from .training.manifest import Clips, read_manifest


def finetune(manifest, checkpoint, output, instrument, epochs, min_recall=0.0):
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    if output.exists():
        raise ValueError("Choose a new checkpoint path.")
    if not 0 <= min_recall <= 1:
        raise ValueError("Minimum validation recall must be between 0 and 1.")
    rows = read_manifest(manifest, required_labels=(instrument,))
    model, checkpoint_id, thresholds, version = load_classifier(checkpoint)
    column = LABELS.index(instrument)
    prior = model[-1]
    head = nn.Linear(prior.in_features, 1)
    with torch.no_grad():
        head.weight.copy_(prior.weight[column:column + 1])
        head.bias.copy_(prior.bias[column:column + 1])
    backbone = model[:-1].requires_grad_(False)
    training = DataLoader(Clips(rows["train"]), batch_size=16, shuffle=True,
                          generator=torch.Generator().manual_seed(42))
    validation = DataLoader(Clips(rows["validation"]), batch_size=16)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    objective = nn.BCEWithLogitsLoss()
    best = None
    for epoch in range(epochs):
        observed = set()
        for features, targets, quiet in training:
            active = ~quiet
            if not active.any():
                continue
            active_targets = targets[active, column]
            observed.update(active_targets.tolist())
            with torch.no_grad():
                embeddings = backbone(features[active])
            optimizer.zero_grad()
            loss = objective(head(embeddings).flatten(), active_targets)
            loss.backward()
            optimizer.step()
        if observed != {0.0, 1.0}:
            raise ValueError("Training needs non-quiet positive and negative clips for the selected instrument.")
        with torch.no_grad():
            prior.weight[column].copy_(head.weight[0])
            prior.bias[column].copy_(head.bias[0])
        _, scores, targets = clip_predictions(
            model, validation, lambda logits, actual: objective(logits[:, column], actual[:, column]),
        )
        try:
            point = fit_operating_points(
                scores, targets, rows["validation"], labels=(instrument,), min_recall=min_recall,
            )[instrument]
        except OperatingPointUnavailable as error:
            print(f"Epoch {epoch + 1} | {error}")
            continue
        cutoff, recall, specificity = point
        rank = ((recall + specificity) / 2, min(recall, specificity))
        print(f"Epoch {epoch + 1} | {instrument} @ {cutoff:.0%} | validation recall "
              f"{recall:.3f}, specificity {specificity:.3f}")
        if best is None or rank > best[0]:
            best = rank, cutoff, head.weight.detach().clone(), head.bias.detach().clone()
    if best is None:
        raise ValueError("No epoch produced a cutoff that met the validation targets.")
    _, cutoff, weight, bias = best
    with torch.no_grad():
        prior.weight[column].copy_(weight[0])
        prior.bias[column].copy_(bias[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save({
            "version": version, "weights": model.state_dict(),
            "thresholds": thresholds | {instrument: cutoff},
            "parent_checkpoint_sha256": checkpoint_id,
        }, stream)
    print(f"Saved {output}")
