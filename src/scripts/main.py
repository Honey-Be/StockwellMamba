import argparse
import os
import sys
import time
import datetime
import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, DistributedSampler

# 프로젝트 루트 경로 추가 (모듈 import를 위해)
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.stockwell_mamba.v1 import StockwellMambaV1

def get_args_parser():
    parser = argparse.ArgumentParser('StockwellMambaV1 Training', add_help=False)
    
    # Model parameters
    parser.add_argument('--model', default='stockwell_mamba', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--img-size', default=224, type=int, help='images input size')
    parser.add_argument('--embed-dim', default=64, type=int, help='embedding dimension')
    parser.add_argument('--depth', default=4, type=int, help='model depth')
    parser.add_argument('--state-dim', default=16, type=int, help='mamba state dimension')

    # Training parameters
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--lr', default=1e-3, type=float)
    parser.add_argument('--weight-decay', default=0.05, type=float)
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--clip-grad', type=float, default=None, help='Gradient clipping')

    # Data parameters
    parser.add_argument('--data-path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--no_amp', action='store_true', help='Disable AMP training')
    parser.add_argument('--print-freq', default=10, type=int, help='print frequency')

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--local_rank', default=-1, type=int)
    
    return parser

def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print

def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True
    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print(f'| distributed init (rank {args.rank}): {args.dist_url}', flush=True)
    torch.distributed.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                         world_size=args.world_size, rank=args.rank)
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)

class NativeScaler:
    state_dict_key = "amp_scaler"
    def __init__(self):
        self._scaler = torch.amp.GradScaler('cuda')

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            self._scaler.step(optimizer)
            self._scaler.update()

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    print_freq: int = 10):
    model.train(True)
    metric_logger = {'loss': 0.0}
    
    header = 'Epoch: [{}]'.format(epoch)
    
    for i, (samples, _) in enumerate(data_loader):
        # Reconstruction Task: Target is the Input itself
        samples = samples.to(device, non_blocking=True)
        targets = samples 

        with torch.cuda.amp.autocast(enabled=loss_scaler is not None):
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        
        if loss_scaler is not None:
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)
        else:
            loss.backward(create_graph=is_second_order)
            if max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        metric_logger['loss'] += loss_value

        if i % print_freq == 0 and i > 0:
            print(f'{header} [{i}/{len(data_loader)}] Loss: {loss_value:.6f}')

    # Average loss
    avg_loss = metric_logger['loss'] / len(data_loader)
    print(f"Averaged stats: loss: {avg_loss:.6f}")
    return {'loss': avg_loss}

def main():
    parser = argparse.ArgumentParser('StockwellMambaV1 training script', parents=[get_args_parser()])
    args = parser.parse_args()
    
    init_distributed_mode(args)

    device = torch.device(args.device)

    # Fix the seed for reproducibility
    seed = args.seed + (args.rank if args.distributed else 0)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Data loading code
    # ImageNet Reconstruction: Simple transforms
    transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform)

    if args.distributed:
        num_tasks = args.world_size
        global_rank = args.rank
        sampler_train = DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    data_loader_train = DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    print(f"Creating model: {args.model}")
    # Model Init
    model = StockwellMambaV1(
        img_size=(args.img_size, args.img_size),
        in_chans=3,
        embed_dim=args.embed_dim,
        depth=args.depth,
        state_dim=args.state_dim
    )
    
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Loss Function (Reconstruction)
    criterion = nn.MSELoss()

    loss_scaler = NativeScaler() if not args.no_amp else None

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)
            
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, args.print_freq
        )
        
        # Save Checkpoint
        if args.output_dir:
            checkpoint_paths = [os.path.join(args.output_dir, f'checkpoint_{epoch}.pth')]
            if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
                checkpoint_paths.append(os.path.join(args.output_dir, 'checkpoint_last.pth'))
            
            for checkpoint_path in checkpoint_paths:
                # Save only on master
                if args.rank == 0:
                    torch.save({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'args': args,
                        'scaler': loss_scaler.state_dict() if loss_scaler else None,
                    }, checkpoint_path)

        print(f"Epoch {epoch} complete. Train Loss: {train_stats['loss']:.6f}")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    main()