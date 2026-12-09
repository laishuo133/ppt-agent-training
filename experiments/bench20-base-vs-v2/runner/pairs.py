"""Score only closed trajectories. Hand the stateless judge unlabelled pairs."""
import fcntl,hashlib,json,random,time
from pathlib import Path
from blind import judge_pair,save
from compare import P,E,O,ARMS,summarize
names=['Base','V2']
keys=list(P['cases'])
order=[False,True]*10
random.Random(42).shuffle(order)
cache=E/'paired-audit';cache.mkdir(exist_ok=True)
def collect(key):
    dest=cache/(key+'.json')
    paths=[O/key/arm/'trajectory.jsonl' for arm in ARMS]
    try:
        if any(json.loads(f.read_text().splitlines()[-1])['event']!='end' for f in paths):return
    except (ValueError,IndexError,FileNotFoundError):return
    with (cache/'.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        fingerprints=[hashlib.sha256(f.read_bytes()).hexdigest() for f in paths]
        if dest.exists():
            item=json.loads(dest.read_text());assert item['trajectory_hashes']==fingerprints
            return item
        data={k:summarize(key,arm) for k,arm in zip(names,ARMS)}
        report=None
        if all(row['valid_pptx'] and row['preview'] for row in data.values()):
            report=judge_pair(key,P['cases'][key],{k:row['preview'] for k,row in data.items()},order[keys.index(key)])
        result=dict(key=key,trajectory_hashes=fingerprints,metrics=data,judge=report)
        save(dest,result)
        print('checked',key,'valid pair',bool(report),flush=True)
        return result
if __name__=='__main__':
    remaining=keys.copy()
    while remaining:
        for key in remaining[:]:
            if collect(key):remaining.remove(key)
        if remaining:time.sleep(30)
