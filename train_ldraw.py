"""CPU Stage 0A LDraw training. Resume with --resume and a larger --epochs."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.train.stages import Stage0Mesh2TokenTrainer


def split(rows, reserved=()):
    good = [r for r in rows if 'agreement' in r or 'pos_ratio' in r]
    families = sorted({r['family'] for r in good})
    # Keep all pilot families on the training side.
    fixed = {r['family'] for r in good if r['part'] in reserved}
    families = sorted(set(families) - fixed)
    random.Random(42).shuffle(families)
    n = max(1, len(families) // 10)
    if len(families) <= 2*n:
        raise ValueError('Need at least three families')
    return [[r['part'] for r in good if r['family'] in group]
            for group in (families[2*n:] + sorted(fixed), families[:n], families[n:2*n])]


def batch(cache, ids, rng, balanced=False):
    rows = []
    for name in ids:
        a = cache[name]
        if balanced:
            pools = [np.flatnonzero(a['labels'] == k) for k in (0, 1)]
            q = np.concatenate([rng.choice(pool, 256, replace=len(pool) < 256)
                                for pool in pools])
        else:
            q = rng.choice(len(a['xyz']), 512, replace=False)
        row = dict(points_a=a['points'][rng.choice(len(a['points']), 512, replace=False)],
                   global_feat_a=a['features'], occ_query_xyz=a['xyz'][q],
                   occ_targets=a['labels'][q])
        if 'udf' in a:
            row['udf_targets'] = a['udf'][q]
        rows.append(row)
    return {key: torch.from_numpy(np.stack([row[key] for row in rows])) for key in rows[0]}


@torch.no_grad()
def evaluate(t, cache, ids):
    t.encoder.eval()
    t.aux_heads.eval()
    rng = np.random.default_rng(123)
    logits, labels, errors = [], [], []
    for i in range(0, len(ids), 4):
        b = batch(cache, ids[i:i+4], rng)
        e = t.encoder(b['points_a'], b['global_feat_a'])
        l, d = t.aux_heads.decode_part(e, b['occ_query_xyz'])
        logits.append(l)
        if 'udf_targets' in b:
            errors.append((d - b['udf_targets']).abs())
        labels.append(b['occ_targets'])
    x, y = torch.cat(logits), torch.cat(labels)
    p, truth = x >= 0, y.bool()
    return dict(udf_mae_mm=5*torch.cat(errors).mean().item() if errors else None, bce=F.binary_cross_entropy_with_logits(x, y).item(),
                iou=((p & truth).sum() / (p | truth).sum().clamp_min(1)).item(),
                all_inside_iou=y.mean().item())


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    root, out = args.data, args.run
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((root / 'manifest.json').read_text())
    pilot = root / 'pilot.json'
    reserved = {r['part'] for r in json.loads(pilot.read_text())} if pilot.exists() else set()
    train, val, test = split(rows, reserved)
    groups = dict(train=train, val=val, test=test)
    print('split', {k: len(v) for k,v in groups.items()})
    cache = {}
    for name in train + val + test:
        with np.load(root / (name + '.npz')) as f:
            cache[name] = dict(f)
    formats = {'udf' in a for a in cache.values()}
    if len(formats) != 1:
        raise ValueError("Mixed parity and UDF caches")
    flood = formats.pop()
    sample_ids = random.Random(42).sample(train, min(len(train), 256))
    t = Stage0Mesh2TokenTrainer(Mesh2Token(), Mesh2TokenStage0AuxHeads(), lr=args.lr)
    last = out / 'last.pt'
    start, best = 0, -1.0
    if args.resume:
        ck = torch.load(last, weights_only=True)
        if ck['groups'] != groups:
            raise ValueError('split changed')
        for key in ('encoder', 'aux_heads', 'optimizer'):
            getattr(t, key).load_state_dict(ck[key])
        start, best = ck['epoch'], ck['best']
        torch.set_rng_state(ck['rng'])
    elif last.exists():
        raise FileExistsError('Use --resume or another --run')
    elif args.init:
        if out.resolve() == args.init.parent.resolve() or (out/'best.pt').exists():
            raise FileExistsError(out)
        if json.loads((args.init.parent/'split.json').read_text()) != groups:
            raise ValueError('split changed')
        ck = torch.load(args.init, weights_only=True)
        for key in ('encoder','aux_heads'):
            getattr(t,key).load_state_dict(ck[key])
        start = ck['epoch']
        best = evaluate(t, cache, val)['iou']
        torch.save(ck, out/'best.pt')
        print('warm start',start,'lr',args.lr,'baseline',best)
    (out / 'split.json').write_text(json.dumps(groups, indent=2))
    print('initial val', evaluate(t, cache, val))
    for epoch in range(start+1, args.epochs+1):
        rng = np.random.default_rng(epoch)
        order = rng.permutation(train)
        losses = []
        for i in range(0, len(order), 4):
            loss = t.train_step(batch(cache, order[i:i+4], rng, balanced=not flood)).total.item()
            if not np.isfinite(loss):
                raise FloatingPointError(loss)
            if i == 0:
                grad = t.encoder.part_proj[0].weight.grad.norm().item()
                print('epoch', epoch, 'projection gradient', grad)
                if not 0 < grad < float('inf'):
                    raise RuntimeError('invalid projection gradient')
            losses.append(loss)
        metrics = evaluate(t, cache, val)
        print(epoch, 'train_sample', evaluate(t, cache, sample_ids), 'train_loss', float(np.mean(losses)), 'val', metrics)
        if metrics['iou'] > best:
            best = metrics['iou']
            torch.save(dict(encoder=t.encoder.state_dict(), aux_heads=t.aux_heads.state_dict(),
                            epoch=epoch), out / 'best.tmp')
            (out / 'best.tmp').replace(out / 'best.pt')
        torch.save(dict(encoder=t.encoder.state_dict(), aux_heads=t.aux_heads.state_dict(),
                        optimizer=t.optimizer.state_dict(), epoch=epoch, best=best,
                        rng=torch.get_rng_state(), groups=groups), out / 'last.tmp')
        (out / 'last.tmp').replace(last)
    ck = torch.load(out / 'best.pt', weights_only=True)
    t.encoder.load_state_dict(ck['encoder'])
    t.aux_heads.load_state_dict(ck['aux_heads'])
    print('best train', evaluate(t, cache, train))
    print('best epoch', ck['epoch'], 'test', evaluate(t, cache, test))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--data', type=Path, default=Path('data/flood64'))
    p.add_argument('--run', type=Path, default=Path('runs/flood64'))
    p.add_argument('--init',type=Path)
    p.add_argument('--lr',type=float,default=.0003)
    main(p.parse_args())
