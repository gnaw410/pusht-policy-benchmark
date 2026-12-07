"""Lock fixed checkpoints, then run disjoint development/final paired evaluations."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

from bc import sha256


def main() -> None:
    protocol=json.loads(Path('outputs/chunk_bc_protocol.json').read_text())
    trained=Path('outputs/chunk_bc_60epochs/training.json')
    if not trained.exists():raise RuntimeError('Training must complete before evaluation')
    t=json.loads(trained.read_text())
    if t['settings']['epochs']!=protocol['training']['epochs']:raise ValueError('Training epochs differ from protocol')
    checkpoints={'single':Path('outputs/bc_from_scratch_60epochs/best.pt'),'chunk':Path('outputs/chunk_bc_60epochs/best.pt')}
    lock={'timestamp_utc':datetime.now(timezone.utc).isoformat(),
          'checkpoint_sha256':{name:sha256(path) for name,path in checkpoints.items()},
          'protocol_sha256':sha256(Path('outputs/chunk_bc_protocol.json')),
          'note':'Locked before any development/final rollouts; no search or model changes permitted in this experiment'}
    with Path('outputs/chunk_bc_evaluation_lock.json').open('x',encoding='utf-8') as handle:
        json.dump(lock,handle,indent=2)
    for stage in ['development','final']:
        seeds=protocol[stage]['seeds']
        for name,policy in [('single','bc'),('chunk','chunk_bc')]:
            output=f"outputs/{'bc' if name=='single' else 'chunk_bc'}_{'dev_10' if stage=='development' else 'final_30'}"
            command=['benchmark.py','--policy',policy,'--checkpoint',str(checkpoints[name]),'--episodes',str(len(seeds)),
                     '--start-seed',str(seeds[0]),'--videos','1' if stage=='development' else '2','--output',output]
            print('STAGE',stage,name,flush=True)
            subprocess.run([sys.executable,'-u','-X','utf8',*command],check=True)
    subprocess.run([sys.executable,'-X','utf8','verify_artifacts.py','outputs/bc_dev_10','outputs/chunk_bc_dev_10',
                    'outputs/bc_final_30','outputs/chunk_bc_final_30','--output','outputs/chunk_bc_verification.json'],check=True)
    subprocess.run([sys.executable,'-u','-X','utf8','chunk_bc_report.py'],check=True)
    Path('outputs/chunk_bc_complete.json').write_text(json.dumps({'complete':True,'locked_checkpoints':lock,'protocol':protocol},indent=2),encoding='utf-8')


if __name__=='__main__':main()
