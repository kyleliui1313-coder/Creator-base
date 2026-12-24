"""Build filtered indices without modifying any source caches."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
from creator_base.train.stages import ZeroLeakageFilter
from creator_base.geometry.stage0b_contacts import parse_ldraw_assembly
D=Path(__file__).parent
lib=Path("data/raw/ldraw")
original=json.loads((D/"splits_lock.json").read_text())
zl=ZeroLeakageFilter(original)
assert len(zl.heldout_omr_set_ids)==40 and len(zl.excluded_ldraw_part_ids)==15
blocked=set(zl.excluded_ldraw_part_ids)
refs=defaultdict(set)
for f in (lib/"parts").glob("*.dat"):
    for line in f.read_text(errors="ignore").splitlines():
        if line.startswith("1 "):
            tok=line.split(maxsplit=14)
            if len(tok)==15:
                refs[tok[14].lower().replace("\\","/")].add(f.name.lower())
rows=json.loads(Path("data/flood64/manifest.json").read_text())
while True:
    prev=len(blocked)
    for child in sorted(blocked):
        blocked.update(refs[child])
    for field in ("family","geometry"):
        flags={r[field] for r in rows if r['part']+'.dat' in blocked}
        blocked.update(r['part']+'.dat' for r in rows if r[field] in flags)
    if len(blocked)==prev:break
clean=original['zero_leakage_exclusions']
clean['excluded_ldraw_part_ids']=sorted(blocked)
clean['heldout_omr_set_ids']=sorted(zl.heldout_omr_set_ids)
(D/'expanded_lock.json').write_text(json.dumps(clean,indent=2))
split=json.loads(Path('data/spatial_v1/split.json').read_text())
s={k:[n for n in ids if n+'.dat' not in blocked] for k,ids in split.items()}
(D/'clean_split.json').write_text(json.dumps(s,indent=2))
audit={'excluded':sorted(blocked),'counts':{k:len(v) for k,v in s.items()},'removed':{k:sorted(set(ids)-set(s[k])) for k,ids in split.items()}}
print(audit,flush=True)
source=Path('../ToyCreatorStudio/model-creator/data/omr_hf_4wheel')
seen=set()
valid={}
reject={}
for f in sorted(source.glob('*.mpd')):
    if not zl.is_omr_set_allowed(f.stem):
        reject[f.name]='heldout';continue
    inst=parse_ldraw_assembly(f)
    if any(Path(i.part_id).name.lower() in blocked for i in inst):
        reject[f.name]='excluded component';continue
    sig=hashlib.sha256(repr(sorted((i.part_id,i.translation_mm.round(4).tolist(),i.rotation.round(5).tolist()) for i in inst)).encode()).hexdigest()
    if len(inst)<2 or sig in seen:
        reject[f.name]='empty/duplicate';continue
    seen.add(sig)
    valid[f.name]=len(inst)
omr=D/'omr'
omr.mkdir(exist_ok=True)
for f in valid:
    (omr/f).write_bytes((source/f).read_bytes())
audit.update(omr=valid,rejected=reject)
print(len(valid),len(reject),sum(valid.values()),flush=True)
(D/'audit.json').write_text(json.dumps(audit,indent=2))
