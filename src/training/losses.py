from __future__ import annotations

import torch
import torch.nn.functional as F


def vision_loss(model, batch, *, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    logits = model(pixel_values=images).logits
    return F.cross_entropy(logits.float(), labels), (logits, labels)


def language_loss(model, batch, *, device):
    input_ids, targets = (value.to(device) for value in batch)
    logits = model(input_ids=input_ids).logits
    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
    return loss, (logits, targets)


def distillation_loss(student_logits, teacher_logits, targets=None, *, temperature=2.0, hard_label_weight=0.5):
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError("Distillation temperature must be positive")
    student_flat = student_logits.float().reshape(-1, student_logits.size(-1))
    teacher_flat = teacher_logits.detach().float().reshape(-1, teacher_logits.size(-1))
    soft = F.kl_div(
        F.log_softmax(student_flat / temperature, dim=-1),
        F.softmax(teacher_flat / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature ** 2)
    if targets is None:
        return soft
    hard = F.cross_entropy(
        student_logits.float().reshape(-1, student_logits.size(-1)), targets.reshape(-1)
    )
    alpha = float(hard_label_weight)
    return (1.0 - alpha) * soft + alpha * hard
