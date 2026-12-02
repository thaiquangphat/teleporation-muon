from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.data.language import build_language_loaders
from src.data.vision import build_vision_loaders
from src.models.factory import apply_lora, load_model, load_tokenizer
from src.optimizers.factory import build_optimizer
from src.teleportation import TeleportationEngine, build_criterion
from src.teleportation.adapters import build_adapter
from .checkpoint import save_checkpoint
from .losses import distillation_loss, language_loss, vision_loss
from .schedule import TeleportationSchedule


def read_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("Experiment YAML must contain a mapping at the top level")
    return config


def _device(config: dict) -> torch.device:
    requested = str(config.get("training", {}).get("device", "cuda"))
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision.lower() in {"bf16", "bfloat16"}:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and precision.lower() in {"fp16", "float16"}:
        return torch.autocast("cuda", dtype=torch.float16)
    from contextlib import nullcontext
    return nullcontext()


def _enable_gradient_checkpointing(model, config: dict) -> None:
    enabled = bool(config.get("training", {}).get("gradient_checkpointing", False))
    if not enabled:
        return
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    else:
        print("Warning: gradient_checkpointing was requested but this model does not expose the HF API")


def _build_teleportation(model, optimizer, config, task):
    tele_cfg = config.get("teleportation", {})
    if not bool(tele_cfg.get("enabled", False)):
        return None
    if not any(bool(group.get("use_muon", False)) for group in optimizer.param_groups):
        raise ValueError("Teleportation currently requires optimizer.name='muon'")
    if str(config.get("finetuning", {}).get("method", "full")).lower() == "lora":
        raise NotImplementedError("PEFT LoRA + teleportation is not implemented yet")
    architecture = str(config.get("model", {}).get("architecture", "vit"))
    adapter = build_adapter(architecture)
    criterion = build_criterion(tele_cfg)
    if criterion.name == "nds" and task != "vision":
        raise NotImplementedError(
            "The current NDS integration is limited to vision models; language NDS "
            "needs its own second-order validation and attention-backend coverage."
        )
    if criterion.name == "nds":
        training_cfg = config.get("training", {})
        if str(training_cfg.get("precision", "none")).lower() not in {"none", "fp32", "float32"}:
            raise ValueError("Run NDS candidate scoring in full precision (training.precision: none)")
        if bool(training_cfg.get("gradient_checkpointing", False)):
            raise ValueError("Disable gradient checkpointing for NDS second-order candidate scoring")
    if criterion.name == "nds" and any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise ValueError("NDS currently requires FP32 trainable model parameters")
    if criterion.name == "nuclear_pre_orth":
        muon_groups = [g for g in optimizer.param_groups if bool(g.get("use_muon", False))]
        if any(not bool(g.get("nesterov", False)) for g in muon_groups):
            raise ValueError("nuclear_pre_orth requires optimizer.nesterov=true")
    return TeleportationEngine(adapter, criterion, tele_cfg)


def _vision_run(config: dict, mode: str):
    device = _device(config)
    model, init_info = load_model(config, task="vision")
    model = apply_lora(model, config).to(device)
    _enable_gradient_checkpointing(model, config)
    train_loader, val_loader = build_vision_loaders(config)
    optimizer = build_optimizer(
        model, config.get("optimizer", {}),
        architecture=str(config.get("model", {}).get("architecture", "vit")),
        lora=str(config.get("finetuning", {}).get("method", "full")).lower() == "lora",
    )
    engine = _build_teleportation(model, optimizer, config, "vision")
    return _fit_vision(model, optimizer, train_loader, val_loader, config, device, engine, init_info)


def _language_run(config: dict, mode: str):
    device = _device(config)
    tokenizer = load_tokenizer(config)
    model, init_info = load_model(config, task="language", tokenizer=tokenizer)
    model = apply_lora(model, config).to(device)
    _enable_gradient_checkpointing(model, config)
    train_loader, val_loader, test_loader, sizes = build_language_loaders(config, tokenizer)
    optimizer = build_optimizer(
        model, config.get("optimizer", {}),
        architecture=str(config.get("model", {}).get("architecture", "gpt2_custom")),
        lora=str(config.get("finetuning", {}).get("method", "full")).lower() == "lora",
    )
    engine = _build_teleportation(model, optimizer, config, "language")
    result = _fit_language(model, optimizer, train_loader, val_loader, config, device, engine, init_info, sizes)
    result["test_loader"] = test_loader
    return result


def _fit_vision(model, optimizer, train_loader, val_loader, config, device, engine, init_info):
    training_cfg = config.get("training", {})
    epochs = int(training_cfg.get("epochs", 10))
    max_steps = int(training_cfg.get("max_steps", 0))
    grad_accum = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max_steps if max_steps > 0 else epochs * updates_per_epoch
    tele_schedule = TeleportationSchedule(
        config.get("teleportation", {}), "vision", updates_per_epoch, total_steps
    )
    precision = str(training_cfg.get("precision", "none"))
    output_dir = Path(config.get("output_dir", "./outputs/vision"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    global_step = 0
    history = []

    for epoch in range(1, epochs + 1):
        tele_schedule.begin_epoch(epoch)
        model.train()
        total_loss, total_count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(tqdm(train_loader, desc=f"train {epoch}/{epochs}")):
            if max_steps > 0 and global_step >= max_steps:
                break
            def loss_closure(candidate_model):
                images, labels = batch
                images, labels = images.to(device), labels.to(device)
                # NDS relies on second derivatives; configure its experiment
                # with precision=none. Nuclear scoring supports mixed precision.
                with _autocast(device, precision):
                    return F.cross_entropy(candidate_model(pixel_values=images).logits.float(), labels)
            update_boundary = batch_index % grad_accum == 0
            if (engine is not None and update_boundary and
                    tele_schedule.should_teleport(
                        epoch=epoch, step=global_step + 1,
                        update_index=batch_index // grad_accum,
                    )):
                engine.search(model=model, optimizer=optimizer, batch=batch,
                              loss_closure=loss_closure, step=global_step)
            with _autocast(device, precision):
                loss, (logits, labels) = vision_loss(model, batch, device=device)
            window_start = (batch_index // grad_accum) * grad_accum
            window_size = min(grad_accum, len(train_loader) - window_start)
            (loss / window_size).backward()
            total_loss += float(loss.detach().item()) * labels.size(0)
            total_count += labels.size(0)
            final_batch = batch_index + 1 == len(train_loader)
            update_now = (batch_index + 1) % grad_accum == 0 or final_batch
            if update_now:
                if float(training_cfg.get("grad_clip", 0.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg["grad_clip"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if max_steps > 0 and global_step >= max_steps:
                break
        val_loss, accuracy = _evaluate_vision(model, val_loader, device, precision)
        record = {"epoch": epoch, "step": global_step,
                  "train_loss": total_loss / max(total_count, 1),
                  "val_loss": val_loss, "val_accuracy": accuracy}
        history.append(record)
        save_checkpoint(str(output_dir / "last.pt"), model, optimizer,
                        epoch=epoch, step=global_step, metric=accuracy, config=config)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_checkpoint(str(output_dir / "best.pt"), model, optimizer,
                            epoch=epoch, step=global_step, metric=accuracy, config=config)
        print(record)
        if max_steps > 0 and global_step >= max_steps:
            break
    return {"best_accuracy": best_accuracy, "history": history, "initialization": init_info}

def _evaluate_vision(model, loader, device, precision):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with _autocast(device, precision):
                logits = model(pixel_values=images).logits
                loss = F.cross_entropy(logits, labels)
            loss_sum += float(loss.item()) * labels.size(0)
            correct += int((logits.argmax(-1) == labels).sum().item())
            total += labels.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def _fit_language(model, optimizer, train_loader, val_loader, config, device, engine, init_info, sizes):
    training_cfg = config.get("training", {})
    epochs = int(training_cfg.get("epochs", 1))
    max_steps = int(training_cfg.get("max_steps", 1000))
    grad_accum = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max_steps if max_steps > 0 else epochs * updates_per_epoch
    tele_schedule = TeleportationSchedule(
        config.get("teleportation", {}), "language", updates_per_epoch, total_steps
    )
    precision = str(training_cfg.get("precision", "none"))
    output_dir = Path(config.get("output_dir", "./outputs/language"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(tqdm(train_loader, desc=f"train {epoch}/{epochs}")):
            if max_steps > 0 and global_step >= max_steps:
                break
            def loss_closure(candidate_model):
                inputs, targets = (v.to(device) for v in batch)
                with _autocast(device, precision):
                    logits = candidate_model(input_ids=inputs).logits
                    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
            update_boundary = batch_index % grad_accum == 0
            if (engine is not None and update_boundary and
                    tele_schedule.should_teleport(
                        epoch=epoch, step=global_step + 1,
                        update_index=batch_index // grad_accum,
                    )):
                engine.search(model=model, optimizer=optimizer, batch=batch,
                              loss_closure=loss_closure, step=global_step)
            with _autocast(device, precision):
                loss, _ = language_loss(model, batch, device=device)
            window_start = (batch_index // grad_accum) * grad_accum
            window_size = min(grad_accum, len(train_loader) - window_start)
            (loss / window_size).backward()
            train_loss_sum += float(loss.detach().item())
            batches += 1
            final_batch = batch_index + 1 == len(train_loader)
            update_now = (batch_index + 1) % grad_accum == 0 or final_batch
            if update_now:
                if float(training_cfg.get("grad_clip", 0.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg["grad_clip"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if max_steps > 0 and global_step >= max_steps:
                break
        val_loss = _evaluate_language(model, val_loader, device, precision)
        record = {"epoch": epoch, "step": global_step,
                  "train_loss": train_loss_sum / max(batches, 1),
                  "val_loss": val_loss,
                  "val_perplexity": math.exp(min(val_loss, 20.0))}
        history.append(record)
        save_checkpoint(str(output_dir / "last.pt"), model, optimizer,
                        epoch=epoch, step=global_step, metric=val_loss, config=config)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(str(output_dir / "best.pt"), model, optimizer,
                            epoch=epoch, step=global_step, metric=val_loss, config=config)
        print(record)
        if max_steps > 0 and global_step >= max_steps:
            break
    return {"best_val_loss": best_val_loss, "history": history,
            "initialization": init_info, "dataset_sizes": sizes}

def _evaluate_language(model, loader, device, precision):
    model.eval()
    loss_sum, token_count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            inputs, targets = (v.to(device) for v in batch)
            with _autocast(device, precision):
                logits = model(input_ids=inputs).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            loss_sum += float(loss.item())
            token_count += targets.numel()
    return loss_sum / max(token_count, 1)


def run_standard(config: dict):
    task = str(config.get("task", "vision")).lower()
    mode = str(config.get("mode", "scratch")).lower()
    if task == "vision":
        return _vision_run(config, mode)
    if task in {"language", "causal_lm", "lm"}:
        return _language_run(config, mode)
    raise ValueError(f"Unsupported task {task!r}")


def run_distillation(config: dict):
    task = str(config.get("task", "vision")).lower()
    device = _device(config)
    teacher_cfg = dict(config)
    teacher_cfg["mode"] = "finetune"
    teacher_cfg["model"] = config["teacher"]["model"]
    student_cfg = dict(config)
    student_cfg["mode"] = str(config.get("student_mode", "scratch"))
    student_cfg["model"] = config["student"]["model"]
    teacher, teacher_info = load_model(teacher_cfg, task=task)
    teacher.eval().to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    tokenizer = None
    if task in {"language", "lm", "causal_lm"}:
        tokenizer = load_tokenizer(student_cfg)
        teacher_tokenizer = load_tokenizer(teacher_cfg)
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError(
                "Teacher and student tokenizers must have identical token-to-id mappings "
                "for logit distillation. Use a shared tokenizer or sequence distillation instead."
            )
        teacher_vocab = int(getattr(teacher.config, "vocab_size", -1))
        student_vocab = int(getattr(student_cfg["model"], "vocab_size", teacher_vocab))
        if teacher_vocab > 0 and student_vocab > 0 and teacher_vocab != student_vocab:
            raise ValueError("Teacher/student vocabularies must match for logit distillation")
    student, student_info = load_model(student_cfg, task=task, tokenizer=tokenizer)
    student = apply_lora(student, student_cfg).to(device)
    _enable_gradient_checkpointing(student, student_cfg)
    optimizer = build_optimizer(
        student, config.get("optimizer", {}),
        architecture=str(student_cfg["model"].get("architecture", "vit")),
        lora=str(student_cfg.get("finetuning", {}).get("method", "full")).lower() == "lora",
    )
    teleport_cfg = dict(config)
    teleport_cfg["model"] = student_cfg["model"]
    teleport_cfg["finetuning"] = student_cfg.get("finetuning", {})
    engine = _build_teleportation(student, optimizer, teleport_cfg, task)
    if task == "vision":
        train_loader, val_loader = build_vision_loaders(config)
    else:
        train_loader, val_loader, _test_loader, sizes = build_language_loaders(config, tokenizer)
    return _fit_distillation(teacher, student, optimizer, train_loader, val_loader,
                             config, device, engine, task, teacher_info, student_info)


def _fit_distillation(teacher, student, optimizer, train_loader, val_loader,
                      config, device, engine, task, teacher_info, student_info):
    training_cfg = config.get("training", {})
    epochs = int(training_cfg.get("epochs", 10))
    max_steps = int(training_cfg.get("max_steps", 0))
    precision = str(training_cfg.get("precision", "none"))
    distill_cfg = config.get("distillation", {})
    temperature = float(distill_cfg.get("temperature", 2.0))
    hard_weight = float(distill_cfg.get("hard_label_weight", 0.5))
    grad_accum = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max_steps if max_steps > 0 else epochs * updates_per_epoch
    tele_schedule = TeleportationSchedule(
        config.get("teleportation", {}), task, updates_per_epoch, total_steps
    )
    output_dir = Path(config.get("output_dir", "./outputs/distillation"))
    output_dir.mkdir(parents=True, exist_ok=True)
    global_step, best_metric = 0, (-1.0 if task == "vision" else float("inf"))
    history = []

    for epoch in range(1, epochs + 1):
        tele_schedule.begin_epoch(epoch)
        student.train()
        loss_sum, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(tqdm(train_loader, desc=f"distill {epoch}/{epochs}")):
            if max_steps > 0 and global_step >= max_steps:
                break
            if task == "vision":
                x, y = batch
                x, y = x.to(device), y.to(device)
                with torch.no_grad():
                    with _autocast(device, precision):
                        teacher_logits = teacher(pixel_values=x).logits
                def loss_closure(candidate):
                    with _autocast(device, precision):
                        logits = candidate(pixel_values=x).logits
                    return distillation_loss(logits, teacher_logits, y,
                                             temperature=temperature, hard_label_weight=hard_weight)
            else:
                x, y = (v.to(device) for v in batch)
                with torch.no_grad():
                    with _autocast(device, precision):
                        teacher_logits = teacher(input_ids=x).logits
                def loss_closure(candidate):
                    with _autocast(device, precision):
                        logits = candidate(input_ids=x).logits
                    return distillation_loss(logits, teacher_logits, y,
                                             temperature=temperature, hard_label_weight=hard_weight)
            update_boundary = batch_index % grad_accum == 0
            if (engine is not None and update_boundary and
                    tele_schedule.should_teleport(
                        epoch=epoch, step=global_step + 1,
                        update_index=batch_index // grad_accum,
                    )):
                engine.search(model=student, optimizer=optimizer, batch=batch,
                              loss_closure=loss_closure, step=global_step)
            loss = loss_closure(student)
            window_start = (batch_index // grad_accum) * grad_accum
            window_size = min(grad_accum, len(train_loader) - window_start)
            (loss / window_size).backward()
            loss_sum += float(loss.detach().item())
            n_batches += 1
            final_batch = batch_index + 1 == len(train_loader)
            update_now = (batch_index + 1) % grad_accum == 0 or final_batch
            if update_now:
                if float(training_cfg.get("grad_clip", 0.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), float(training_cfg["grad_clip"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
        if task == "vision":
            val_loss, metric = _evaluate_vision(student, val_loader, device, precision)
            record = {"epoch": epoch, "step": global_step,
                      "distillation_loss": loss_sum / max(n_batches, 1),
                      "val_loss": val_loss, "val_accuracy": metric}
            improved = metric > best_metric
        else:
            metric = _evaluate_language(student, val_loader, device, precision)
            record = {"epoch": epoch, "step": global_step,
                      "distillation_loss": loss_sum / max(n_batches, 1),
                      "val_loss": metric, "val_perplexity": math.exp(min(metric, 20.0))}
            improved = metric < best_metric
        history.append(record)
        save_checkpoint(str(output_dir / "last.pt"), student, optimizer,
                        epoch=epoch, step=global_step, metric=metric, config=config)
        if improved:
            best_metric = metric
            save_checkpoint(str(output_dir / "best.pt"), student, optimizer,
                            epoch=epoch, step=global_step, metric=metric, config=config)
        print(record)
        if max_steps > 0 and global_step >= max_steps:
            break
    return {"best_metric": best_metric, "history": history,
            "teacher_initialization": teacher_info, "student_initialization": student_info}
