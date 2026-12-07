"""Create a short evidence-based demo; source seeds and outcomes remain visible."""
from pathlib import Path
import json
import cv2
import imageio.v2 as imageio
import numpy as np


def main() -> None:
    root=Path('outputs')
    destination=root/'demo.mp4'
    examples=[('random_30',1000),('ddpm100_30',1000),('ddpm20_30',1000),('ddpm20_30',1001)]
    with imageio.get_writer(str(destination),fps=10,macro_block_size=8) as writer:
        for experiment,seed in examples:
            rows=[json.loads(x) for x in (root/experiment/'episodes.jsonl').read_text().splitlines()]
            row=next(x for x in rows if x['seed']==seed)
            capture=cv2.VideoCapture(str(root/experiment/f'seed_{seed}.mp4'))
            frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            for index in range(0,frame_count,2):
                capture.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok,frame=capture.read()
                if not ok:
                    raise RuntimeError('Source demo frame decode failed')
                canvas=np.full((768,680,3),255,dtype=np.uint8)
                canvas[80:760]=frame
                cv2.putText(canvas,f'{experiment} | seed {seed}',(15,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(30,30,30),2)
                cv2.putText(canvas,f"Success: {row['success']} | max coverage {row['max_coverage']:.3f} | playback 2x",(15,55),cv2.FONT_HERSHEY_SIMPLEX,0.55,(30,30,30),1)
                writer.append_data(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
            capture.release()
    capture=cv2.VideoCapture(str(destination))
    print('Demo',destination,'frames',int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),'fps',capture.get(cv2.CAP_PROP_FPS))
    assert capture.read()[0]
    capture.release()


if __name__=='__main__':
    main()
