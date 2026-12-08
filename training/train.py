"""Distributed two-GPU Path Credit GRPO trainer for Path-Rank."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from .common import load_config, rows, save, seed_all
from .dataset import load_library, load_pairs, masks_for
from .path_credit_grpo import build_pa_grpo_rollout, pa_grpo_loss
from skillcomposer.reranker import PathReranker


def sum_gradients(parameters):
    """Sum gradients across ranks; per-rank losses are already weighted by local/global valid counts."""
    flat = torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters]
    )
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    start = 0
    for p in parameters:
        view = flat[start : start + p.numel()].view_as(p)
        if p.grad is None:
            p.grad = view.clone()
        else:
            p.grad.copy_(view)
        start += p.numel()



def run(args):
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 2:
        raise ValueError("Launch one node with torchrun --standalone --nproc-per-node=2")
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Two visible CUDA GPUs are required")

    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    torch.set_num_threads(4)

    out = Path(args.output)
    setup_error = [None]
    if rank == 0:
        try:
            if out.exists() and any(out.iterdir()):
                raise ValueError("Choose an empty output directory")
            out.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as error:
            setup_error[0] = str(error)
    dist.broadcast_object_list(setup_error, src=0)
    if setup_error[0] is not None:
        raise RuntimeError(setup_error[0])

    config = load_config(args.config)
    train_cfg = config["training"]
    if train_cfg["pairs_per_rollout"] != 2 or train_cfg["grpo_updates_per_rollout"] != 2:
        raise ValueError("Expected pairs_per_rollout=2 and grpo_updates_per_rollout=2")

    seed_all(train_cfg["seed"])
    library = load_library(args.library)
    pairs = load_pairs(args.train, library, train_cfg["candidates_per_state"])
    if args.smoke:
        pairs = pairs[:32]

    model = PathReranker(
        args.backbone,
        max_length=config["model"]["max_length"],
        train=True,
        lora_r=config["model"]["lora_r"],
        lora_alpha=config["model"]["lora_alpha"],
        device=f"cuda:{local}",
    )
    params = [p for p in model.model.parameters() if p.requires_grad]
    for p in params:
        dist.broadcast(p.data, 0)

    optimizer = torch.optim.AdamW(params, lr=train_cfg["learning_rate"], weight_decay=0.0)
    generator = torch.Generator(device=f"cuda:{local}").manual_seed(train_cfg["seed"] + 1009 * rank)

    if rank == 0:
        save(
            out / "manifest.json",
            dict(
                config=config,
                world_size=dist.get_world_size(),
                effective_pairs_per_rollout=2,
                pairs=len(pairs),
                trainable_parameters=sum(p.numel() for p in params),
                smoke=args.smoke,
            ),
        )

    start = time.time()
    steps = skipped = rollouts = 0
    token_cache = {}
    epochs = 1 if args.smoke else train_cfg["epochs"]

    for epoch in range(epochs):
        order = list(pairs)
        random.Random(train_cfg["seed"] + epoch).shuffle(order)
        for offset in range(0, len(order), 2):
            global_batch = order[offset : offset + 2]
            local_batch = global_batch[rank : rank + 1]
            tokens = []
            for pair in local_batch:
                if pair["pair_id"] not in token_cache:
                    token_cache[pair["pair_id"]] = model.encode_pair(pair, library)
                tokens.extend(token_cache[pair["pair_id"]])

            rollout = None
            local_valid = 0
            model.model.eval()
            if local_batch:
                with torch.no_grad():
                    old = model.score_tokens(tokens, train_cfg["microbatch_pairs"]).reshape(2, -1)
                    rollout = build_pa_grpo_rollout(
                        old,
                        old.flip(0),
                        masks_for(local_batch, f"cuda:{local}"),
                        group_size=train_cfg["group_size"],
                        temperature=train_cfg["temperature"],
                        credit_margin=train_cfg["credit_margin"],
                        credit_weight=train_cfg["credit_weight"],
                        max_deficit=train_cfg["max_credit_deficit"],
                        generator=generator,
                    )
                    local_valid = int(rollout["valid"].sum())

            valid_count = torch.tensor(local_valid, device=f"cuda:{local}", dtype=torch.int64)
            dist.all_reduce(valid_count)
            global_valid = int(valid_count)
            rollouts += 1

            if not global_valid:
                skipped += 1
            else:
                for update in range(train_cfg["grpo_updates_per_rollout"]):
                    optimizer.zero_grad(set_to_none=True)
                    loss_value = 0.0
                    if local_valid:
                        model.model.train()
                        scores = model.score_tokens(tokens, train_cfg["microbatch_pairs"]).reshape(2, -1)
                        loss = pa_grpo_loss(scores, rollout, train_cfg["temperature"], train_cfg["clip_eps"])
                        loss = loss * (local_valid / global_valid)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite loss")
                        loss.backward()
                        loss_value = float(loss.detach())

                    sum_gradients(params)
                    grad = torch.nn.utils.clip_grad_norm_(params, train_cfg["gradient_clip"])
                    if not torch.isfinite(grad):
                        raise FloatingPointError("Non-finite synchronized gradient")
                    optimizer.step()
                    steps += 1

                    total_loss = torch.tensor(loss_value, device=f"cuda:{local}")
                    dist.all_reduce(total_loss)
                    if rank == 0:
                        with (out / "training.jsonl").open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    dict(
                                        epoch=epoch + 1,
                                        rollout=rollouts,
                                        update_in_rollout=update + 1,
                                        optimizer_steps=steps,
                                        loss=float(total_loss),
                                        grad_norm=float(grad),
                                        valid_states=global_valid,
                                        total_states=2 * len(global_batch),
                                        elapsed_seconds=time.time() - start,
                                    )
                                )
                                + "\n"
                            )

            info = dict(
                stage="training",
                epoch=epoch + 1,
                epochs=epochs,
                pairs_done=min(offset + 2, len(order)),
                pairs_total=len(order),
                optimizer_steps=steps,
                rollouts=rollouts,
                skipped_rollouts=skipped,
                elapsed_seconds=time.time() - start,
            )
            if rank == 0:
                save(out / "status.json", info)
                if rollouts % 20 == 0 or args.smoke:
                    print(json.dumps(info), flush=True)
            if args.smoke and rollouts >= 8:
                break

        if rank == 0:
            model.save(out / f"epoch_{epoch + 1}_adapter")
        dist.barrier()

    if steps == 0:
        raise RuntimeError("No valid training updates")
    if rank == 0:
        model.save(out / "final_adapter")
        save(
            out / "status.json",
            dict(
                stage="complete",
                pairs=len(pairs),
                optimizer_steps=steps,
                rollouts=rollouts,
                skipped_rollouts=skipped,
                elapsed_seconds=time.time() - start,
                adapter=str(out / "final_adapter"),
                smoke=args.smoke,
            ),
        )
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description="Train Path-Rank with Path Credit GRPO")
    parser.add_argument("--train", required=True, type=Path, help="Path-pair JSONL")
    parser.add_argument("--library", required=True, type=Path, help="Skill library JSONL")
    parser.add_argument("--backbone", required=True, type=Path, help="Local R3 reranker checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="Empty training output directory")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("defaults.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Run a short GPU training check")
    args = parser.parse_args()
    if "RANK" not in os.environ:
        parser.error("Start training with torchrun --standalone --nproc-per-node=2")
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
