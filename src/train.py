"""Fine-tune Motion324 + TRoPE with the objective in Eq. (12)."""

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from motion324 import (Motion324Dataset, Motion324TRoPE, collate_samples, load_config,
                      load_weights, seed_everything)


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    import random
    random.seed(seed)


def make_optimizer(model, config):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        new = name.startswith(('trope.plta.', 'trope.retrieval.'))
        decay = parameter.ndim >= 2
        groups.setdefault((new, decay), []).append(parameter)
    return torch.optim.AdamW([dict(params=params,
        lr=config.training.new_lr if new else config.training.lr,
        weight_decay=config.training.weight_decay if decay else 0.0)
        for (new, decay), params in groups.items()],
        betas=(config.training.beta1, config.training.beta2))


def make_scheduler(optimizer, warmup, steps):
    def multiplier(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            prediction = model(batch)['pcd_moved'].float()
        totals[0] += (prediction - batch['point_clouds']).square().sum()
        totals[1] += batch['point_clouds'].numel()
    if dist.is_initialized():
        dist.all_reduce(totals)
    model.train()
    return (totals[0] / totals[1]).item()


def save_checkpoint(path, model, optimizer, scheduler, step, best, config):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    step=step, best_val_mse=best,
                    config=OmegaConf.to_container(config, resolve=True)), temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description='Fine-tune TRoPE on Motion324-format data.')
    parser.add_argument('--motion324-root', required=True)
    parser.add_argument('--config', default='configs/trope.yaml')
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--init-checkpoint')
    initialization.add_argument('--resume')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--train-split', required=True)
    parser.add_argument('--val-split')
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--batch-size', type=int, help='Per-process batch size.')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=777)
    args = parser.parse_args()
    config = load_config(args.config, args.motion324_root)
    for key, value in [('train_steps', args.steps), ('batch_size_per_gpu', args.batch_size),
                       ('num_workers', args.workers)]:
        if value is not None:
            config.training[key] = value
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device(args.device)
    if device.type == 'cpu':
        os.environ.setdefault('XFORMERS_DISABLED', '1')
    if world > 1:
        if device.type == 'cuda':
            device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
            torch.cuda.set_device(device)
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    seed_everything(args.seed + rank)
    training = config.training
    if training.train_steps < 1 or training.batch_size_per_gpu < 1 or training.grad_accum_steps < 1:
        raise ValueError('Steps, batch size and gradient accumulation must be positive.')
    data = Motion324Dataset(args.data_root, args.train_split, config)
    sampler = DistributedSampler(data, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(data, batch_size=training.batch_size_per_gpu, sampler=sampler,
                        shuffle=sampler is None, num_workers=training.num_workers,
                        collate_fn=collate_samples, worker_init_fn=worker_seed,
                        drop_last=True, pin_memory=device.type == 'cuda')
    if not len(loader):
        raise ValueError('The training split is smaller than the per-process batch size.')
    val_loader = None
    if args.val_split:
        validation = Motion324Dataset(args.data_root, args.val_split, config, training=False)
        validation = Subset(validation, list(range(rank, len(validation), world)))
        val_loader = DataLoader(validation, batch_size=1, num_workers=training.num_workers,
                                collate_fn=collate_samples, worker_init_fn=worker_seed)

    model = Motion324TRoPE(config, args.motion324_root).to(device)
    checkpoint = load_weights(model, args.resume or args.init_checkpoint, initialize=not args.resume)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, training.warmup, training.train_steps)
    amp = device.type == 'cuda' and training.use_amp
    step, best = 0, float('inf')
    if args.resume:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        step, best = checkpoint['step'], checkpoint['best_val_mse']
    del checkpoint
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None) \
        if world > 1 else model
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, output / 'config.yaml')
        print(f'Global batch: {training.batch_size_per_gpu * world * training.grad_accum_steps}')
    if world > 1:
        dist.barrier()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch, micro_step = 0, 0
    while step < training.train_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = to_device(batch, device)
            batch['step'] = step
            update = (micro_step + 1) % training.grad_accum_steps == 0
            context = wrapped.no_sync() if world > 1 and not update else nullcontext()
            with context:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    metrics = wrapped(batch)['loss_metrics']
                    loss = metrics['loss'] / training.grad_accum_steps
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite training loss at update {step}.')
                loss.backward()
            micro_step += 1
            if not update:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), training.grad_clip_norm,
                                           error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and (step == 1 or step % training.print_every == 0):
                print(f'update={step} mse={metrics["coord_mse"].item():.6f} '
                      f'cvar={metrics["cvar"].item():.6f}', flush=True)
            if step % training.checkpoint_every == 0 or step == training.train_steps:
                if val_loader is not None:
                    val_mse = validate(model, val_loader, device, amp)
                    if val_mse < best:
                        best = val_mse
                        if rank == 0:
                            save_checkpoint(output / 'best.pt', model, optimizer, scheduler,
                                             step, best, config)
                    if rank == 0:
                        print(f'validation_mse={val_mse:.6f} best={best:.6f}', flush=True)
                if rank == 0:
                    save_checkpoint(output / 'latest.pt', model, optimizer, scheduler,
                                     step, best, config)
            if step >= training.train_steps:
                break
        epoch += 1
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
