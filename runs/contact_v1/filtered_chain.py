"""After filtered Stage 0A finishes, run one complete OMR epoch and a local ADD pilot."""
import json
from pathlib import Path
import time
import subprocess
import sys
from datetime import datetime

d=Path(__file__).resolve().parent

def wait_for_training():
    print("Waiting for final evaluation of filtered epoch 20",datetime.now(),flush=True)
    # Follow the log instead of using the appearance of best.pt as a completion signal.
    while True:
        log=(d/'clean0a.log').read_text(errors='replace')
        if 'best epoch ' in log and "'udf_mae_mm'" in log.split('best epoch ')[-1] and ' test ' in log.split('best epoch ')[-1]:
            return
        if 'Traceback' in (d/'clean0a.err').read_text(errors='replace'):
            raise RuntimeError('Filtered Stage 0A failed. Inspect clean0a.err.')
        time.sleep(30)

def train():
    import numpy as np,torch
    from torch.utils.data import DataLoader
    from creator_base.models.mesh2token import Mesh2Token,Mesh2TokenStage0AuxHeads
    from creator_base.train.stage0b import Stage0BConfig,Stage0BContactTrainer,Stage0BDataset
    from creator_base.train.stages import ZeroLeakageFilter
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    out=d/'clean0b'
    if out.exists():raise FileExistsError(out)
    split=json.loads((d/'clean0a'/'split.json').read_text())
    lock=ZeroLeakageFilter.from_lock_file(d/'expanded_lock.json')
    assert split==json.loads((d/'clean_split.json').read_text())
    assert all(lock.is_part_allowed(n) for values in split.values() for n in values)
    assert torch.load(d/'clean0a'/'last.pt',weights_only=True,map_location='cpu')['epoch']==20
    ds=[Stage0BDataset(d/'pairs',k) for k in ('train','val')]
    seen=set()
    for batch in ds:
        sets={r['set_id'] for r in batch.pairs}
        assert sets and sets.isdisjoint(seen) and all(lock.is_omr_set_allowed(n) for n in sets)
        assert all(lock.is_part_allowed(pid) for pid in batch.parts)
        seen.update(sets)
    train_loader=DataLoader(ds[0],batch_size=4,shuffle=True)
    val_loader=DataLoader(ds[1],batch_size=4)
    class ProgressTrainer(Stage0BContactTrainer):
        step=0
        def train_step(self,batch):
            loss=super().train_step(batch)
            self.step+=1
            if self.step%100==0 or self.step==1:
                print(datetime.now(),'Stage 0B',self.step,len(train_loader),loss.total.item(),flush=True)
            return loss
    trainer=ProgressTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads(),
                            Stage0BConfig(lr=.00008,min_lr=.00001,contact_pos_weight=64.,contact_distance_scale_mm=5.))
    report=trainer.load_stage0a_checkpoint(d/'clean0a'/'best.pt')
    assert report['loaded_encoder'] and report['loaded_aux']
    assert not any(report[k] for k in ('encoder_missing','encoder_unexpected','aux_missing','aux_unexpected'))
    print('Start OMR',report,flush=True)
    print(trainer.fit(train_loader,val_loader,epochs=1,out_dir=out),flush=True)
    subprocess.run([sys.executable,'-B','-u',str(d/'steps.py'),'--filtered'],check=True)
    print('ADD pilot done',datetime.now(),flush=True)

if __name__=='__main__':
    wait_for_training()
    train()
