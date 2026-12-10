"""Physical SO100 cube-to-tray task. No welds, teleports, or scripted object motion.

Six position targets in radians, in official Menagerie actuator order. This is
a NEW simulated task/calibration, not the old real SO100 dataset's units.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent
JOINTS=['Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll','Jaw']
HOME=np.array([0.,-1.57,1.57,1.57,-1.57,.8])


def build_model() -> str:
    tree=ET.parse(ROOT/'vendor/so100/so_arm100.xml')
    root=tree.getroot()
    root.find('compiler').set('meshdir',str(ROOT/'vendor/so100/assets'))
    option=root.find('option');option.set('timestep','0.002');option.set('integrator','implicitfast')
    # Existing joint defaults, inertias, contact meshes, and physical pads retained.
    root.remove(root.find('keyframe'))
    world=root.find('worldbody')
    ET.SubElement(world,'light',pos='0 -0.1 1',dir='0 0 -1',diffuse='.8 .8 .8')
    ET.SubElement(world,'geom',name='table',type='plane',size='1 1 .02',rgba='.3 .36 .4 1',friction='1 .005 .0001')
    ET.SubElement(world,'camera',name='top',pos='.35 -.48 .5',xyaxes='.625 .781 0 -.568 .454 .685',fovy='48')
    fixed=root.find(".//body[@name='Fixed_Jaw']")
    ET.SubElement(fixed,'site',name='tcp',pos='-.013 -.095 0',size='.003',rgba='0 0 0 0')
    # Wrist camera looks along the hand's -y direction; away from camera body.
    ET.SubElement(fixed,'camera',name='wrist',pos='0 -.025 .04',xyaxes='1 0 0 0 .496 -.868',fovy='70')
    body=ET.SubElement(world,'body',name='cube',pos='0 -.23 .02')
    ET.SubElement(body,'freejoint',name='cube_joint')
    ET.SubElement(body,'geom',name='cube_geom',type='box',size='.02 .02 .02',mass='.018',rgba='.85 .12 .08 1',
                  friction='1 .005 .0001',condim='4',solref='.008 1')
    tray=ET.SubElement(world,'body',name='tray',pos='.10 -.22 0')
    ET.SubElement(tray,'geom',name='tray_bottom',type='box',pos='0 0 .003',size='.04 .04 .003',rgba='.15 .4 .85 1')
    for x,y,sx,sy in [(-.043,0,.003,.046),(.043,0,.003,.046),(0,-.043,.04,.003),(0,.043,.04,.003)]:
        ET.SubElement(tray,'geom',type='box',pos=f'{x} {y} .015',size=f'{sx} {sy} .015',rgba='.15 .4 .85 1')
    ET.SubElement(root,'visual')
    return ET.tostring(root,encoding='unicode')


class SO100Env:
    fps=30
    def __init__(self, render: bool=True):
        self.model=mujoco.MjModel.from_xml_string(build_model())
        self.data=mujoco.MjData(self.model)
        self.ik_data=mujoco.MjData(self.model)
        self.tcp=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_SITE,'tcp')
        self.fixed=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'Fixed_Jaw')
        self.cube=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'cube')
        self.tray=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'tray')
        self.cube_qpos=int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'cube_joint')])
        self.limits=self.model.actuator_ctrlrange.copy()
        self.renderer=mujoco.Renderer(self.model,height=256,width=256) if render else None
        self.frames=0;self.lifted=False;self.stable=0;self.stable_v2=0

    def reset(self,seed: int) -> dict:
        rng=np.random.default_rng(seed)
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:6]=HOME;self.data.ctrl[:]=HOME
        self.data.qpos[self.cube_qpos:self.cube_qpos+3]=[rng.uniform(-.025,.025),rng.uniform(-.245,-.215),.02]
        self.data.qpos[self.cube_qpos+3:self.cube_qpos+7]=[1,0,0,0]
        self.frames=0;self.lifted=False;self.stable=0;self.stable_v2=0
        for _ in range(150):mujoco.mj_step(self.model,self.data)
        self.initial_cube=self.data.xpos[self.cube].copy()
        return self.observation() if self.renderer else {}

    def step(self,action: np.ndarray,observe: bool=True) -> tuple[dict,dict]:
        action=np.asarray(action,dtype=float)
        if action.shape!=(6,) or not np.isfinite(action).all():raise ValueError('finite six-radian targets required')
        self.data.ctrl[:]=np.clip(action,self.limits[:,0],self.limits[:,1])
        # Alternate 16/17 physics substeps: exact 30Hz average on .002s timestep.
        count=round((self.frames+1)/30/.002)-round(self.frames/30/.002)
        for _ in range(count):mujoco.mj_step(self.model,self.data)
        self.frames+=1
        p=self.data.xpos[self.cube].copy();goal=self.data.xpos[self.tray]
        self.lifted=bool(self.lifted or p[2]>.065)
        # Require lifted first, inside tray, released and stationary for 15 frames.
        inside=abs(p[0]-goal[0])<.025 and abs(p[1]-goal[1])<.025 and .018<p[2]<.045
        speed=np.linalg.norm(self.data.qvel[6:9])
        released=self.data.qpos[5]>.35 and np.linalg.norm(p-self.data.site_xpos[self.tcp])>.035
        self.stable=self.stable+1 if self.lifted and inside and speed<.035 and released else 0
        # Task v2 success: same but without the release requirement (user-approved 2026-12-10).
        self.stable_v2=self.stable_v2+1 if self.lifted and inside and speed<.035 else 0
        info={'success':bool(self.stable>=15),'success_v2':bool(self.stable_v2>=15),'lifted':self.lifted,'inside_tray':bool(inside),'cube_pos':p.tolist(),
              'speed':float(speed),'stable_frames':self.stable,'stable_frames_v2':self.stable_v2,'frame':self.frames}
        return self.observation() if observe and self.renderer else {},info

    def observation(self) -> dict:
        row={'observation.state':self.data.qpos[:6].copy().astype(np.float32),
             'task':'Pick up the red cube and place it in the blue tray.'}
        if self.renderer:
            for camera in ['top','wrist']:
                self.renderer.update_scene(self.data,camera=camera)
                row[f'observation.images.{camera}']=self.renderer.render().copy()
        return row

    def ik(self,position: np.ndarray,guess: np.ndarray|None=None) -> np.ndarray:
        q=(self.data.qpos[:6].copy() if guess is None else guess.copy())
        lower,upper=self.limits[:5,0]+1e-5,self.limits[:5,1]-1e-5
        def residual(x):
            self.ik_data.qpos[:6]=np.r_[x,.8]
            mujoco.mj_forward(self.model,self.ik_data)
            R=self.ik_data.xmat[self.fixed].reshape(3,3)
            return np.r_[self.ik_data.site_xpos[self.tcp]-position,.12*(R[:,1]-[0,0,1]),.02*x[4]]
        result=least_squares(residual,np.clip(q[:5],lower,upper),bounds=(lower,upper),max_nfev=150,
                             ftol=1e-9,xtol=1e-9,gtol=1e-9)
        if np.linalg.norm(residual(result.x)[:3])>.008:raise ValueError(f'IK position unreachable {position} error {residual(result.x)}')
        return np.r_[result.x,q[5]]

    def close(self) -> None:
        if self.renderer:self.renderer.close()


if __name__=='__main__':
    from PIL import Image
    env=SO100Env();obs=env.reset(0)
    print('home TCP',env.data.site_xpos[env.tcp],'cube',env.initial_cube,'limits',env.limits)
    for name in ['top','wrist']:Image.fromarray(obs[f'observation.images.{name}']).save(ROOT/f'{name}_initial.png')
    for p in [[0,-.23,.1],[0,-.23,.014],[.10,-.22,.1]]:
        q=env.ik(np.array(p));print('IK',p,q)
    env.close()
