"""Check saved benchmark evidence without rerunning the policies."""
import argparse
import json
from pathlib import Path
import cv2


def verify(directory: Path) -> dict:
    run=json.loads((directory/'run.json').read_text())
    rows=[json.loads(line) for line in (directory/'episodes.jsonl').read_text().splitlines() if line.strip()]
    if len(rows)!=run['settings']['episodes']:
        raise ValueError(f'{directory}: incomplete episodes')
    if len({r['seed'] for r in rows})!=len(rows):
        raise ValueError(f'{directory}: duplicate seeds')
    for row in rows:
        path=directory/f"seed_{row['seed']}_trajectory.json"
        trajectory=json.loads(path.read_text())
        if len(trajectory)!=row['steps'] or len(row['select_ms'])!=row['steps']:
            raise ValueError(f'{path}: step count mismatch')
        maximum=max(t['coverage'] for t in trajectory)
        if abs(maximum-row['max_coverage'])>1e-9:
            raise ValueError(f'{path}: coverage mismatch')
        if row['success'] != any(t['coverage']>0.95 for t in trajectory):
            raise ValueError(f'{path}: success threshold mismatch')
    video_count=0
    for video in directory.glob('*.mp4'):
        capture=cv2.VideoCapture(str(video))
        ok,_=capture.read()
        frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if not ok or frame_count<1:
            raise ValueError(f'Unreadable video: {video}')
        seed=int(video.stem.removeprefix('seed_'))
        expected=next(r['steps'] for r in rows if r['seed']==seed)
        if frame_count!=expected:
            raise ValueError(f'{video}: frame count {frame_count} != {expected}')
        video_count+=1
    return {'run':directory.name,'episodes_verified':len(rows),'videos_verified':video_count,'passed':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=Path('outputs/verification.json'))
    args=p.parse_args()
    results=[verify(directory) for directory in args.runs]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
