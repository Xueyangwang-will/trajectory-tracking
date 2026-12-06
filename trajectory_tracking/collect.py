"""Closed-loop SONIC trajectory collection in free-base MuJoCo, no DDS/hardware.

Run from repo root: python -m trajectory_tracking.collect
All per-tick arrays share t[k]: state before action[k], token[k] drives that action.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from trajectory_tracking.arm_export import soften
from trajectory_tracking.paths import ROOT, DEPLOY
from trajectory_tracking.sonic_decoder import (
    CONTROL_HZ, SonicDecoder, RobotState, POLICY_TO_MUJOCO as ORDER,
    DEFAULT_JOINT_POS as DEFAULT, ARMATURE as ARM,
    EFFORT_FOR_ACTION_SCALE as EFFORT, ACTION_SCALE as SCALE, KP, KD,
)
DT = 1 / CONTROL_HZ


def rot(q):
    return Rotation.from_quat(np.asarray(q)[..., [1,2,3,0]])


def yaw(q):
    w,x,y,z = q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def sample(frames, indices):
    indices = np.clip(indices, 0, len(frames)-1)
    a = np.floor(indices).astype(int)
    b = np.minimum(a+1,len(frames)-1)
    w = (indices-a)[:,None]
    result = frames[a]*(1-w)+frames[b]*w
    # Pairwise quaternion slerp with sign correction.
    q0,q1 = frames[a,3:7], frames[b,3:7].copy()
    dots = np.sum(q0*q1,axis=1)
    q1[dots<0] *= -1
    theta = np.arccos(np.clip(abs(dots),0,1))[:,None]
    sin = np.sin(theta)
    near = sin < 1e-6
    safe = np.where(near,1,sin)
    qr = np.sin((1-w)*theta)/safe*q0+np.sin(w*theta)/safe*q1
    qr = np.where(near,(1-w)*q0+w*q1,qr)
    result[:,3:7] = qr/np.linalg.norm(qr,axis=1,keepdims=True)
    return result


def session(path, threads=2):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])


def smooth1d(x, win=7):
    """Zero-phase Hann smoothing along time axis to remove high-frequency jitter."""
    if win <= 1 or len(x) < 2:
        return x.copy()
    k = np.hanning(win + 2)[1:-1]
    k /= k.sum()
    p = win // 2
    return np.convolve(np.pad(x, (p, win - 1 - p), mode='edge'), k, mode='valid')


def crossfade_plan(old_seg, new_seg, blend_frames=10):
    """Cosine-eased crossfade (linear joints + quaternion slerp) to avoid abrupt pose jumps."""
    m = min(len(old_seg), len(new_seg), blend_frames)
    out = new_seg.copy()
    for j in range(m):
        w = 0.5 * (1.0 - np.cos(np.pi * (j + 1) / (m + 1)))
        out[j] = (1.0 - w) * old_seg[j] + w * new_seg[j]
        pair = np.stack([old_seg[j], new_seg[j]])
        out[j, 3:7] = sample(pair, np.array([w]))[0, 3:7]
    return out


class Sonic:
    def __init__(self,seed=42,*,initial_yaw=0.,initial_xy=(0.,0.),
                 allowed_pred_num_tokens=None):
        self.seed=seed
        self.encoder = session(DEPLOY/'policy/release/model_encoder.onnx')
        self.decoder_runner = SonicDecoder()
        self.decoder = self.decoder_runner.session
        self.planner = session(DEPLOY/'planner/target_vel/V2/planner_sonic.onnx',4)
        start_q = np.array([np.cos(initial_yaw/2),0.,0.,np.sin(initial_yaw/2)])
        self.plan = np.tile(np.r_[initial_xy[0],initial_xy[1],.788740,start_q,DEFAULT],(100,1))
        self.active_plan = None
        self.active_frame = 0
        self.allowed_pred_num_tokens = (
            np.array([[1]*6+[0]*5],np.int64) if allowed_pred_num_tokens is None
            else np.asarray(allowed_pred_num_tokens,np.int64).reshape(1,11)
        )
        self.frame = 0
        self.calls = 0
        self.timings = []
        self.planner_records=[]
        assert self.encoder.get_inputs()[0].shape == [1,1762]
        assert self.decoder.get_inputs()[0].shape == [1,994]

    def replan(self, speed, heading, mode, turn_in_place=False,waypoints=None,gt_xy=None,
               facing_heading=None,shape_fn=None,crossfade_frames=0,move_vec=None):
        old_active = None
        if crossfade_frames > 0:
            src_plan = self.active_plan if self.active_plan is not None else self.plan
            src_frame = self.active_frame if self.active_plan is not None else self.frame
            old_active = sample(src_plan, src_frame + np.arange(100))
        if waypoints is not None:
            # Global targets require the reference context and GT odometry to
            # share a translation origin. This shifts only planner reference XY;
            # it never writes the physical robot root or joint states.
            self.plan[:,:2]+=np.asarray(gt_xy)-sample(self.plan,np.array([self.frame]))[0,:2]
        # Continue the motion context, as in the upstream deployment runtime.
        context = sample(self.plan,self.frame+2+np.arange(4)*50/30)
        if move_vec is not None:
            move_dir = np.array([[float(move_vec[0]), float(move_vec[1]), 0.0]], np.float32)
        else:
            move_dir = np.array([[np.cos(heading),np.sin(heading),0]],np.float32)
        face_h = heading if facing_heading is None else facing_heading
        face_dir = np.array([[np.cos(face_h),np.sin(face_h),0]],np.float32)
        tv = -1.0 if mode == 0 and facing_heading is not None else max(speed,.01)
        inputs = dict(context_mujoco_qpos=context[None].astype(np.float32),
                      target_vel=np.array([tv],np.float32),
                      mode=np.array([mode],np.int64),
                      movement_direction=move_dir if move_vec is not None else (np.zeros_like(move_dir) if turn_in_place else move_dir),
                      facing_direction=face_dir,random_seed=np.array([self.seed+self.calls],np.int64),
                      height=np.array([-1],np.float32),has_specific_target=np.zeros((1,1),np.int64),
                      specific_target_positions=np.zeros((1,4,3),np.float32),
                      specific_target_headings=np.zeros((1,4),np.float32),
                      allowed_pred_num_tokens=self.allowed_pred_num_tokens.copy())
        if waypoints is not None:
            positions,headings=waypoints
            inputs['has_specific_target'][:]=1
            inputs['specific_target_positions'][0]=positions
            inputs['specific_target_headings'][0]=headings
            inputs['allowed_pred_num_tokens'][:]=0
            inputs['allowed_pred_num_tokens'][0,5]=1 # 11 tokens = 44 frames at 30 Hz
        inputs = {i.name: inputs[i.name] for i in self.planner.get_inputs()}
        start=time.perf_counter()
        q,n=self.planner.run(None,inputs)
        self.timings.append(time.perf_counter()-start)
        n=int(np.asarray(n).item())
        assert 4 <= n <= 64
        if waypoints is not None:assert n==44
        self.planner_records.append(dict(context=context.copy(),has_target=int(inputs['has_specific_target'].item()),
            target_positions=inputs['specific_target_positions'][0].copy(),
            target_headings=inputs['specific_target_headings'][0].copy(),prediction_frames=n))
        new=sample(q[0,:n],np.arange(int(n*50/30))*30/50)
        # Insert two frames ahead, eight-frame crossfade (upstream deployment convention).
        old=sample(self.plan,self.frame+np.arange(len(new)+2))
        out=old.copy()
        out[2:]=new
        for j in range(min(8,len(new))):
            w=j/8
            out[2+j]=(1-w)*old[2+j]+w*new[j]
            pair=np.stack([old[2+j],new[j]])
            out[2+j,3:7]=sample(pair,np.array([w]))[0,3:7]
        self.plan=out
        self.frame=0
        self.calls+=1
        if shape_fn is not None or crossfade_frames > 0:
            shaped = shape_fn(self.plan) if shape_fn is not None else self.plan.copy()
            if old_active is not None and crossfade_frames > 0:
                shaped = crossfade_plan(old_active, shaped, blend_frames=crossfade_frames)
            self.active_plan = shaped
            self.active_frame = 0
        else:
            self.active_plan = None
            self.active_frame = 0

    def act(self, data):
        # Edit the resampled reference once per encoder input. The planner
        # keeps the original motion for its next context and crossfade.
        play_plan = self.active_plan if getattr(self, 'active_plan', None) is not None else self.plan
        play_frame = self.active_frame if getattr(self, 'active_plan', None) is not None else self.frame
        encoder_plan = soften(play_plan)
        idx=np.minimum(play_frame+np.arange(10)*5,len(encoder_plan)-1)
        refs=encoder_plan[idx]
        velocities=np.diff(encoder_plan[:,7:],axis=0)/DT
        velocities=np.vstack([velocities,velocities[-1]])
        q=rot(data.qpos[3:7])
        ori=(q.inv()*rot(refs[:,3:7])).as_matrix()[:,:,:2].reshape(-1)
        # Encoder mode 0: only joint q/dq and relative anchor orientation are active.
        # Layout taken verbatim from release/observation_config.yaml.
        enc=np.zeros(1762,np.float32)
        enc[4:294]=refs[:,7:][:,ORDER].ravel()
        enc[294:584]=velocities[idx][:,ORDER].ravel()
        enc[601:661]=ori
        token=self.encoder.run(None,{'obs_dict':enc[None]})[0][0]
        decoded=self.decoder_runner.step(token,RobotState.from_mujoco(data.qpos,data.qvel))
        ref=play_plan[min(play_frame,len(play_plan)-1)].copy()
        self.frame=min(self.frame+1,len(self.plan)-1)
        if getattr(self, 'active_plan', None) is not None:
            self.active_frame=min(self.active_frame+1,len(self.active_plan)-1)
        return decoded.joint_target,token,decoded.action,ref,enc,decoded.observation


class PathTracker:
    def __init__(self,length=24.,amplitude=2.,lookahead=.8,speed=.6,arrival_radius=.18,path_xy=None,
                 *,skip_warmup=False):
        x=np.linspace(0,length,6001)
        # One long smooth S: zero lateral slope at both ends, plus straight run-in/out.
        u=np.clip((x-2)/(length-4),0,1)
        y=amplitude*np.sin(2*np.pi*u)**3
        self.path=np.c_[x,y] if path_xy is None else np.asarray(path_xy,dtype=float).copy()
        if self.path.ndim!=2 or self.path.shape[1]!=2 or len(self.path)<30 or not np.isfinite(self.path).all():
            raise ValueError('Path must have at least 30 finite XY points')
        if np.any(np.linalg.norm(np.diff(self.path,axis=0),axis=1)<1e-8):
            raise ValueError('Consecutive path points must be distinct')
        self.s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.path,axis=0),axis=1))]
        self.lookahead=lookahead
        self.speed=speed
        self.arrival_radius=arrival_radius
        self.last_s=0.
        self.warmup_duration = 0. if skip_warmup else 2.
        self.v = 0.
        self.heading=0.
        self.idle_since=None
        self.arrived_since=None
        self.goal_heading=float(np.arctan2(*(self.path[-1]-self.path[-30])[::-1]))
        self.braking_since=None
        self.heading_error=0.
        self.distance=float('inf')

    def cosine_speed(self,distance):
        # Decelerate over [1.20, 0.30] m, with zero slope at both boundaries.
        u=np.clip((1.2-distance)/(.9),0,1)
        return .15+(.6-.15)*.5*(1+np.cos(np.pi*u))

    def waypoints(self,progress,speed):
        # Last token of an 11-token/44-frame horizon: frames 40..43, 30 Hz.
        # At cruise, the first target is 0.6 * 40/30 = 0.8 m along the path.
        target_s=np.minimum(progress+speed*np.arange(40,44)/30,self.s[-1])
        xy=np.column_stack([np.interp(target_s,self.s,self.path[:,d]) for d in range(2)])
        tangent=np.gradient(self.path,axis=0)
        tangent_heading=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
        headings=np.interp(target_s,self.s,tangent_heading)
        return np.c_[xy,np.full(4,.788740)],headings

    def command(self,t,pos,actual_yaw=0.,actual_vxy=None):
        # Local segment projection; no time-indexed target that can run away from robot.
        lo=max(0,np.searchsorted(self.s,self.last_s-.4)-1)
        hi=min(len(self.s)-1,np.searchsorted(self.s,self.last_s+2.))
        a=self.path[lo:hi]; ab=self.path[lo+1:hi+1]-a
        f=np.clip(np.sum((pos-a)*ab,axis=1)/np.sum(ab*ab,axis=1),0,1)
        proj=a+f[:,None]*ab
        j=np.argmin(np.sum((pos-proj)**2,axis=1))
        i=lo+j
        progress=self.s[i]+f[j]*(self.s[i+1]-self.s[i])
        self.last_s=max(self.last_s,progress)
        tangent=ab[j]/np.linalg.norm(ab[j])
        error=np.cross(np.r_[tangent,0],np.r_[pos-proj[j],0])[2]
        target_s=min(progress+self.lookahead,self.s[-1])
        target=np.array([np.interp(target_s,self.s,self.path[:,d]) for d in range(2)])
        heading=np.arctan2(*(target-pos)[::-1])
        distance=np.linalg.norm(self.path[-1]-pos)
        self.distance=float(distance)
        self.heading_error=float(np.arctan2(np.sin(self.goal_heading-actual_yaw),np.cos(self.goal_heading-actual_yaw)))
        desired=self.speed
        phase=1
        warming_up = t < self.warmup_duration
        if warming_up:
            desired=0;phase=0;heading=0
        elif distance<=1.2:
            if self.braking_since is None:self.braking_since=t
            desired=self.cosine_speed(distance)
            phase=2
        if self.arrived_since is None and not warming_up and distance<=self.arrival_radius:
            self.arrived_since=t
        if self.arrived_since is not None:
            # Position arrival is permanent. Never point back towards the goal.
            heading=self.goal_heading
            target=self.path[-1].copy()
            desired=.15;phase=4
            if self.idle_since is not None or abs(self.heading_error)<=np.deg2rad(15):
                if self.idle_since is None:self.idle_since=t
                desired=0;phase=3
        # Startup ramp only. Braking uses the specified cosine command exactly.
        self.v=min(desired,self.v+.20*DT) if phase in [0,1] else desired
        delta=np.arctan2(np.sin(heading-self.heading),np.cos(heading-self.heading))
        self.heading+=np.clip(delta,-.6*DT,.6*DT)
        mode=0 if phase in [0,3] else 1
        return self.v,self.heading,mode,error,progress,target,phase


class PrecisionTracker(PathTracker):
    """Velocity-mode terminal controller; no root edits or waypoint injection."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.filtered_closing_speed=0.
        self.terminal_brake_done=False
        self.predicted_remaining=float('inf')

    def command(self,t,pos,actual_yaw=0.,actual_vxy=None):
        old_idle=self.idle_since
        result=list(super().command(t,pos,actual_yaw,actual_vxy))
        direction=np.array([np.cos(self.goal_heading),np.sin(self.goal_heading)])
        v=float(np.asarray(actual_vxy)@direction) if actual_vxy is not None else 0.
        self.filtered_closing_speed+=DT/(.2+DT)*(v-self.filtered_closing_speed)
        if self.arrived_since is None:
            if result[-1]==2 and self.distance<.55:
                # The original 0.15 m/s command often yields a stationary pose.
                self.v=max(result[0],.28)
                result[0]=self.v
            return tuple(result)
        if not self.terminal_brake_done:
            self.idle_since=old_idle
            remaining=float((self.path[-1]-pos)@direction)
            self.predicted_remaining=remaining-.25*max(0,self.filtered_closing_speed)
            # Position stays latched. No direction back towards the goal is used.
            # Finish once predicted rest position is near goal, or after 1 s.
            self.terminal_brake_done=(self.predicted_remaining<=.045 or remaining<=0
                                      or t-self.arrived_since>=1.)
            if not self.terminal_brake_done:
                self.v=.28
                return (.28,self.heading,1,*result[3:6],5)
            if abs(self.heading_error)<=np.deg2rad(15):
                self.idle_since=t
                self.v=0.
                return (0.,self.heading,0,*result[3:6],3)
            self.v=.15
            return (.15,self.heading,1,*result[3:6],4)
        return tuple(result)


def wrap_angle(angle):
    return float(np.arctan2(np.sin(angle),np.cos(angle)))


class NaturalTracker(PrecisionTracker):
    """Two-phase (in-place segmented turn -> smooth tracking) trajectory tracker.

    Phase 1 (pure in-place heading alignment, phase=4):
    - Preserves initial yaw with zero translation command (turn_in_place=True).
    - Commands SONIC in bounded 45-deg segments with integral yaw trim near 0
      so actual yaw converges cleanly to < 1.5 deg before walking begins.
    - Shapes the pre-encoder motion reference (shape_turn_plan) so alternating
      swing feet lift early with toes slightly pitched up while the stance foot
      stays anchored, and uses pelvis XY feedback to suppress position drift.
    - Every motion update uses a smooth cosine crossfade (crossfade_plan).

    Phase 2 (path tracking & stopping):
    - Curvature-feedforward tangent preview + gait-filtered lateral error
      (tau=0.25 s) + decoupled facing_direction + virtual goal-ray extension.
    """
    def __init__(self,*args,initial_yaw=0.,initial_xy=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.warmup_duration=0.
        tangent=np.gradient(self.path,axis=0)
        self.tangent_yaw=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
        ds=np.maximum(np.gradient(self.s),1e-6)
        raw_curv=np.abs(np.gradient(self.tangent_yaw)/ds)
        win=min(81,len(raw_curv)//2*2+1)
        self.curvature=np.convolve(raw_curv,np.ones(win)/win,mode='same')
        self.initial_yaw=float(initial_yaw)
        self.start_xy=None if initial_xy is None else np.asarray(initial_xy,dtype=float).copy()
        self.pos_filt=None if initial_xy is None else np.asarray(initial_xy,dtype=float).copy()
        self.vel_filt=np.zeros(2,dtype=float)
        self.turn_move_vec=np.zeros(2,dtype=float)
        self.heading=self.initial_yaw
        self.facing_heading=self.initial_yaw
        self.lat_err_filt=None
        init_err=wrap_angle(self.tangent_yaw[0]-self.initial_yaw)
        self.turn_sign=-1. if abs(init_err)>2.6 else (float(np.sign(init_err)) or -1.)
        self.startup_turning=abs(init_err)>np.deg2rad(3.0)
        self.yaw_int=0.
        self.aligned_ticks=0
        self.turn_done_time=None
        self.turn_exit_yaw_error_deg=None
        self.prediction_seconds=.45

    def shape_turn_plan(self,raw_plan,t_global,pos,actual_yaw,*,
                        lead=5,lift_hp=-.20,lift_knee=.42,lift_ap=-.34,
                        stance_anchor=.45,k_lean=.10):
        """Phase-locked turn-in-place reference shaper:
        1) Removes high-frequency planner jitter while preserving natural balance tilt.
        2) Detects SONIC's own swing vs stance leg and shifts swing lift early (`lead`
           frames ahead) with slight toe-up pitch, while anchoring the stance leg.
        3) Applies subtle pelvis XY drift tilt feedback without fighting SONIC's gait."""
        out=raw_plan.copy()
        n=len(out)
        pos=np.asarray(pos,dtype=float)
        anchor=self.start_xy if self.start_xy is not None else pos
        pf=self.pos_filt if self.pos_filt is not None else pos
        dxy=(pf-anchor)+.16*self.vel_filt
        dx_b=float(np.clip(np.cos(actual_yaw)*dxy[0]+np.sin(actual_yaw)*dxy[1],-.15,.15))
        dy_b=float(np.clip(-np.sin(actual_yaw)*dxy[0]+np.cos(actual_yaw)*dxy[1],-.15,.15))

        # Preserve SONIC's natural balance pitch/roll while smoothing high-frequency jitter.
        eul=rot(out[:,3:7]).as_euler('zyx')
        y_sm=smooth1d(np.unwrap(eul[:,0]),win=7)
        p_sm=smooth1d(eul[:,1],win=7)-k_lean*dx_b
        r_sm=smooth1d(eul[:,2],win=7)+k_lean*dy_b
        q_sm=Rotation.from_euler('zyx',np.c_[y_sm,p_sm,r_sm]).as_quat()
        out[:,3:7]=q_sm[:,[3,0,1,2]]

        # Smooth waist joints (indices 19..21) to eliminate upper-body wobble.
        for j in range(19,22):
            out[:,j]=smooth1d(out[:,j],win=9)

        rem=wrap_angle(self.tangent_yaw[0]-actual_yaw)
        if t_global<.5 and abs(rem)>2.6:
            rem=self.turn_sign*abs(rem)
        amp_scale=float(np.clip(abs(rem)/np.deg2rad(14.),.30,1.))

        # Phase-locked swing detection from SONIC's own planned leg flexion, shifted early.
        l_act=out[:,7+3]-.65*out[:,7+0]
        r_act=out[:,7+9]-.65*out[:,7+6]
        diff=smooth1d(l_act-r_act,win=7)
        diff_e=np.concatenate([diff[lead:],np.full(lead,diff[-1])]) if n>lead else diff
        dc=smooth1d(.45*diff+.55*diff_e,win=7)
        sw_l=np.clip((dc-.025)/.22,0.,1.)
        sw_r=np.clip((-dc-.025)/.22,0.,1.)
        sw_l=(sw_l*sw_l*(3.-2.*sw_l))*amp_scale
        sw_r=(sw_r*sw_r*(3.-2.*sw_r))*amp_scale

        # Anchor the stance leg smoothly toward its local stance posture during opposite swing.
        if stance_anchor>0:
            l_base=np.array([smooth1d(out[:,7+j],win=15) for j in range(6)]).T
            r_base=np.array([smooth1d(out[:,13+j],win=15) for j in range(6)]).T
            w_l=(stance_anchor*sw_r)[:,None]
            w_r=(stance_anchor*sw_l)[:,None]
            out[:,7:13]=(1.-w_l)*out[:,7:13]+w_l*(.5*out[0:1,7:13]+.5*l_base)
            out[:,13:19]=(1.-w_r)*out[:,13:19]+w_r*(.5*out[0:1,13:19]+.5*r_base)

        # Gently enhance swing-foot early lift and toe-up dorsiflexion.
        out[:,7+0]+=lift_hp*sw_l
        out[:,7+3]+=lift_knee*sw_l
        out[:,7+4]=np.clip(out[:,7+4]+lift_ap*sw_l,-.80,.35)
        out[:,7+6]+=lift_hp*sw_r
        out[:,7+9]+=lift_knee*sw_r
        out[:,7+10]=np.clip(out[:,7+10]+lift_ap*sw_r,-.80,.35)

        for j in range(7,19):
            out[:,j]=smooth1d(out[:,j],win=5)
        return self.shape_upright_plan(out,0.,is_turn=True)

    def shape_upright_plan(self,raw_plan,speed,*,is_turn=False):
        """Pre-encoder waist/torso upright trim so the robot stays vertical (~0 deg
        forward/backward lean) during turning, walking, braking, and idle standing."""
        out=raw_plan.copy()
        dp=-.015 if is_turn else (.02+.15*float(np.clip(speed,0.,.60)))
        q_trim=Rotation.from_euler('y',dp)
        q_new=(rot(out[:,3:7])*q_trim).as_quat()
        out[:,3:7]=q_new[:,[3,0,1,2]]
        # Gently center reference waist roll wobble while keeping natural yaw twist.
        out[:,20]=smooth1d(out[:,20],win=7)*.65
        return out

    def command(self,t,pos,actual_yaw=0.,actual_vxy=None,actual_wz=0.):
        pos=np.asarray(pos,dtype=float)
        if self.start_xy is None:
            self.start_xy=pos.copy()
        if self.pos_filt is None:
            self.pos_filt=pos.copy()
        else:
            self.pos_filt+=.25*(pos-self.pos_filt)
        vxy=np.zeros(2,dtype=float) if actual_vxy is None else np.asarray(actual_vxy,dtype=float)
        self.vel_filt+=.25*(vxy-self.vel_filt)
        lo=max(0,np.searchsorted(self.s,self.last_s-.4)-1)
        hi=min(len(self.s)-1,np.searchsorted(self.s,self.last_s+2.))
        a=self.path[lo:hi];ab=self.path[lo+1:hi+1]-a
        f=np.clip(np.sum((pos-a)*ab,axis=1)/np.sum(ab*ab,axis=1),0,1)
        proj=a+f[:,None]*ab
        j=np.argmin(np.sum((pos-proj)**2,axis=1))
        i=lo+j
        progress=float(self.s[i]+f[j]*(self.s[i+1]-self.s[i]))
        self.last_s=max(self.last_s,progress)
        tvec=ab[j]/np.linalg.norm(ab[j])
        error=float(np.cross(np.r_[tvec,0],np.r_[pos-proj[j],0])[2])
        alpha=DT/(.25+DT)
        self.lat_err_filt=error if self.lat_err_filt is None else (
            self.lat_err_filt+alpha*(error-self.lat_err_filt)
        )
        self.distance=float(np.linalg.norm(self.path[-1]-pos))
        self.heading_error=wrap_angle(self.goal_heading-actual_yaw)
        direction_g=np.array([np.cos(self.goal_heading),np.sin(self.goal_heading)])
        v_close=float(vxy@direction_g)
        self.filtered_closing_speed+=DT/(.2+DT)*(v_close-self.filtered_closing_speed)

        # Lookahead marker for logging/visualization (virtually extended past goal).
        target_s=progress+self.lookahead
        if target_s>self.s[-1]:
            target=self.path[-1]+(target_s-self.s[-1])*direction_g
        else:
            target=np.array([np.interp(target_s,self.s,self.path[:,d]) for d in range(2)])

        # Curvature-feedforward tangent preview + bounded gait-filtered lateral correction.
        tan_move=float(np.interp(min(progress+.45,self.s[-1]),self.s,self.tangent_yaw))
        tan_face=float(np.interp(min(progress+.65,self.s[-1]),self.s,self.tangent_yaw))
        corr=float(np.clip(-np.arctan(.95*self.lat_err_filt),-np.deg2rad(42),np.deg2rad(42)))
        if self.distance<.8:
            corr=float(np.clip(corr,-np.deg2rad(20),np.deg2rad(20)))
        des_move=wrap_angle(tan_move+corr)
        des_face=wrap_angle(tan_face+float(np.clip(.55*corr,-np.deg2rad(28),np.deg2rad(28))))

        # Phase 1: Pure segmented in-place turn with continuous pelvis XY drift feedback (< 1.5 deg exit).
        if self.arrived_since is None and self.startup_turning:
            rem_act=wrap_angle(self.tangent_yaw[0]-actual_yaw)
            if t<.5 and abs(rem_act)>2.6:
                rem_act=self.turn_sign*abs(rem_act)
            if abs(rem_act)<np.deg2rad(22.):
                self.yaw_int=float(np.clip(self.yaw_int+1.0*rem_act*DT,-np.deg2rad(16.),np.deg2rad(16.)))
            self.aligned_ticks=self.aligned_ticks+1 if abs(rem_act)<np.deg2rad(1.5) else 0
            if self.aligned_ticks>=3 and t>=.2:
                self.startup_turning=False
                self.turn_done_time=float(t)
                self.turn_exit_yaw_error_deg=float(abs(np.rad2deg(rem_act)))
                self.turn_move_vec=np.zeros(2,dtype=float)
                self.v=.45
                self.heading=actual_yaw
                self.facing_heading=actual_yaw
            else:
                seg_rad=np.deg2rad(35.)
                if abs(rem_act)>seg_rad:
                    seg_target=wrap_angle(actual_yaw+float(np.sign(rem_act))*seg_rad)
                else:
                    seg_target=wrap_angle(self.tangent_yaw[0]+.65*rem_act+self.yaw_int-.10*float(actual_wz))
                # Zero nominal translation + smooth pelvis XY position/velocity drift feedback.
                err_xy=self.pos_filt-self.start_xy
                corr_xy=-4.5*err_xy-.80*self.vel_filt
                cn=float(np.linalg.norm(corr_xy))
                self.turn_move_vec=corr_xy/np.hypot(cn,.05)
                self.facing_heading=seg_target
                self.heading=seg_target
                self.v=float(np.clip(cn,.05,.40))
                return (self.v,self.heading,1,error,progress,target,4)

        # Phase 2: Smooth walking trajectory tracking, braking, and terminal stop.
        c_ahead=float(np.interp(min(progress+.6,self.s[-1]),self.s,self.curvature))
        cruise_v=self.speed*float(np.clip(1.-.50*max(0.,c_ahead-.08),.80,1.))
        desired=cruise_v
        phase=1
        if self.distance<=1.2:
            if self.braking_since is None:
                self.braking_since=t
            desired=self.cosine_speed(self.distance)
            if self.distance<.55:
                desired=max(desired,.28)
            phase=2
        if self.arrived_since is None and self.distance<=self.arrival_radius:
            self.arrived_since=t
        if self.arrived_since is not None:
            des_move=self.goal_heading
            des_face=self.goal_heading
            target=self.path[-1].copy()
            if not self.terminal_brake_done:
                remaining=float((self.path[-1]-pos)@direction_g)
                self.predicted_remaining=remaining-self.prediction_seconds*max(0.,self.filtered_closing_speed)
                self.terminal_brake_done=(
                    self.predicted_remaining<=.045 or remaining<=0. or t-self.arrived_since>=1.
                )
                if not self.terminal_brake_done:
                    desired=.28;phase=5
                elif abs(self.heading_error)<=np.deg2rad(15):
                    self.idle_since=t;desired=0.;phase=3
                else:
                    desired=.25;phase=4
            else:
                if self.idle_since is not None or abs(self.heading_error)<=np.deg2rad(15):
                    if self.idle_since is None:
                        self.idle_since=t
                    desired=0.;phase=3
                else:
                    desired=.25;phase=4

        if phase==1:
            if self.v<.45:
                self.v=min(desired,.45)
            self.v=min(desired,self.v+.35*DT) if desired>self.v else max(desired,self.v-.35*DT)
        else:
            self.v=desired

        slew=1.5
        self.heading=wrap_angle(self.heading+np.clip(wrap_angle(des_move-self.heading),-slew*DT,slew*DT))
        self.facing_heading=wrap_angle(self.facing_heading+np.clip(wrap_angle(des_face-self.facing_heading),-slew*DT,slew*DT))
        mode=0 if phase in [0,3] else 1
        return (self.v,self.heading,mode,error,progress,target,phase)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'outputs/s_curve_v3')
    p.add_argument('--arrival-radius',type=float,default=.18)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--planner-mode',choices=['velocity','waypoints'],default='velocity')
    p.add_argument('--terminal-controller',choices=['legacy','predictive'],default='legacy')
    p.add_argument('--tracking-mode',choices=['natural','legacy'],default='natural',
                   help='natural: stepping-pivot turns + curvature feedforward + decoupled facing; legacy: original pure pursuit')
    p.add_argument('--initial-yaw-deg',type=float,default=0.,help='Initial robot root yaw in degrees')
    p.add_argument('--path-file',type=Path,help='JSON with points [N,2], name and optional id')
    p.add_argument('--duration',type=float,default=100)
    p.add_argument('--length',type=float,default=24)
    p.add_argument('--amplitude',type=float,default=2)
    p.add_argument('--offset',type=float,default=.35,help='Initial lateral offset, metres')
    p.add_argument('--skip-warmup',action='store_true',help='Start normal path tracking on the first tick')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    route=json.loads(args.path_file.read_text()) if args.path_file else None
    initial_yaw=float(np.deg2rad(args.initial_yaw_deg))
    natural_mode=args.tracking_mode=='natural' and args.planner_mode=='velocity'
    start_xy=(float(route['points'][0][0]),float(route['points'][0][1])+args.offset) if route else (0.,args.offset)
    sonic=Sonic(
        seed=args.seed,
        initial_yaw=initial_yaw,
        initial_xy=start_xy,
        allowed_pred_num_tokens=[0,0,0,1,1,1,0,0,0,0,0] if natural_mode else None,
    )
    if natural_mode:
        tracker=NaturalTracker(args.length,args.amplitude,arrival_radius=args.arrival_radius,
                               path_xy=route['points'] if route else None,skip_warmup=args.skip_warmup,
                               initial_yaw=initial_yaw,initial_xy=start_xy)
    else:
        tracker_class=PrecisionTracker if args.terminal_controller=='predictive' else PathTracker
        tracker=tracker_class(args.length,args.amplitude,arrival_radius=args.arrival_radius,
                              path_xy=route['points'] if route else None,skip_warmup=args.skip_warmup)
    model=mujoco.MjModel.from_xml_path(str(DEPLOY/'g1/scene_29dof.xml'))
    model.opt.timestep=.002
    data=mujoco.MjData(model)
    start_q=np.array([np.cos(initial_yaw/2),0.,0.,np.sin(initial_yaw/2)])
    data.qpos[:]=np.r_[start_xy[0],start_xy[1],.788740,start_q,DEFAULT]
    mujoco.mj_forward(model,data)
    logs={k:[] for k in ['t','qpos','qvel','token','action','reference_qpos','target_joint_pos',
                           'command','cross_track_error','progress','lookahead_xy','phase','encoder_obs','decoder_obs','planner_speed',
                           'goal_distance','goal_heading_error','position_arrived']}
    completed=False
    termination_reason='time_limit'
    for k in range(round(args.duration/DT)):
        t=k*DT
        actual_yaw=yaw(data.qpos[3:7])
        if natural_mode:
            speed,heading,mode,error,progress,target,phase=tracker.command(
                t,data.qpos[:2],actual_yaw,data.qvel[:2],data.qvel[5])
        else:
            speed,heading,mode,error,progress,target,phase=tracker.command(
                t,data.qpos[:2],actual_yaw,data.qvel[:2])
        # Pure SONIC: pass the requested speed directly, without a speed PI servo.
        planner_speed=speed
        prev_phase=logs['phase'][-1] if logs['phase'] else None
        replan_interval=(10 if (natural_mode and phase==4) else (5 if (not natural_mode or phase in [2,5]) else 8))
        if k%replan_interval==0 or (prev_phase is not None and phase!=prev_phase):
            points=tracker.waypoints(progress,speed) if args.planner_mode=='waypoints' and phase in [1,2] else None
            facing_h=tracker.facing_heading if natural_mode else None
            startup_turn=natural_mode and phase==4 and tracker.arrived_since is None
            shape_fn=(
                (lambda raw, t_=t, pos_=data.qpos[:2].copy(), ay_=actual_yaw:
                 tracker.shape_turn_plan(raw,t_,pos_,ay_))
                if startup_turn else (
                    (lambda raw, spd_=planner_speed: tracker.shape_upright_plan(raw,spd_,is_turn=False))
                    if natural_mode else None
                )
            )
            crossfade_frames=(
                14 if startup_turn else (
                    12 if natural_mode and (prev_phase==4 or (sonic.active_plan is not None and sonic.active_frame<12 and tracker.turn_done_time is not None and t-tracker.turn_done_time<.5))
                    else 0
                )
            )
            sonic.replan(planner_speed,heading,mode,turn_in_place=(phase==4),waypoints=points,
                         gt_xy=data.qpos[:2],facing_heading=facing_h,
                         shape_fn=shape_fn,crossfade_frames=crossfade_frames,
                         move_vec=(tracker.turn_move_vec if startup_turn else None))
        target_q,token,action,ref,enc,obs=sonic.act(data)
        values=[t,data.qpos.copy(),data.qvel.copy(),token,action,ref,target_q,
                [speed,heading,mode],error,progress,target,phase,enc,obs,planner_speed,
                tracker.distance,tracker.heading_error,tracker.arrived_since is not None]
        for key,value in zip(logs,values):logs[key].append(value)
        # Check recorded, physically simulated states. Never duplicate a hold frame.
        if tracker.idle_since is not None and t-tracker.idle_since>=1.2-1e-8:
            recent=np.array(logs['qvel'][-16:])
            stable=np.max(np.linalg.norm(recent[:,:2],axis=1))<.12
            if stable and abs(tracker.heading_error)<=np.deg2rad(15):
                completed=True
                termination_reason='completed'
                break
        for _ in range(10):
            data.ctrl[:]=np.clip(KP*(target_q-data.qpos[7:])-KD*data.qvel[6:],
                                 model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1])
            mujoco.mj_step(model,data)
        if k%250==0:
            print(f't={t:.1f} s={progress:.2f}/{tracker.s[-1]:.2f} xy={data.qpos[:2]} z={data.qpos[2]:.3f} e={error:.3f} v={np.linalg.norm(data.qvel[:2]):.3f}',flush=True)
        if not np.isfinite(data.qpos).all() or data.qpos[2]<.4:
            print('FAILED: fall/nonfinite state; retaining diagnostic data',flush=True)
            termination_reason='fall_or_nonfinite'
            break
    arrays={key:np.array(v) for key,v in logs.items()}
    arrays.update(path_xy=tracker.path,path_s=tracker.s,frequency_hz=np.array(50))
    for key in ['context','has_target','target_positions','target_headings','prediction_frames']:
        arrays['planner_'+key]=np.array([r[key] for r in sonic.planner_records])
    np.savez_compressed(args.output/'episode.npz',**arrays)
    tail=arrays['t']>arrays['t'][-1]-.3
    cruise=(arrays['phase']==1)&(arrays['t']>10)&(arrays['progress']<tracker.s[-1]-2)
    effective_terminal='predictive' if (natural_mode or args.terminal_controller=='predictive') else 'legacy'
    summary=dict(completed=completed,termination_reason=termination_reason,frames=len(arrays['t']),duration_s=float(arrays['t'][-1]),
                 path_length_m=float(tracker.s[-1]),progress_m=float(arrays['progress'][-1]),
                 cross_track_rmse_m=float(np.sqrt(np.mean(arrays['cross_track_error']**2))),
                 cross_track_max_m=float(np.max(abs(arrays['cross_track_error']))),
                 endpoint_error_m=float(np.linalg.norm(data.qpos[:2]-tracker.path[-1])),
                 final_0_3s_max_speed_mps=float(np.max(np.linalg.norm(arrays['qvel'][tail,:2],axis=1))),
                 final_heading_error_deg=float(np.rad2deg(abs(arrays['goal_heading_error'][-1]))),
                 position_arrived_time_s=tracker.arrived_since,idle_start_time_s=tracker.idle_since,
                 idle_simulated_duration_s=float(arrays['t'][-1]-tracker.idle_since) if tracker.idle_since is not None else 0.,
                 braking_start_time_s=tracker.braking_since,goal_heading_rad=tracker.goal_heading,
                 braking_start_distance_m=1.2,braking_end_distance_m=.30,arrival_radius_m=tracker.arrival_radius,
                 heading_tolerance_deg=15,minimum_idle_hold_s=1.2,
                 pure_sonic=True,speed_pi_enabled=False,encoder_arm_softening=True,
                 tracking_mode='natural' if natural_mode else 'legacy',
                 initial_yaw_deg=float(args.initial_yaw_deg),
                 startup_turn_done_time_s=tracker.turn_done_time if natural_mode else None,
                 startup_turn_exit_yaw_error_deg=tracker.turn_exit_yaw_error_deg if natural_mode else None,
                 planner_random_seed=args.seed,
                 planner_mode=args.planner_mode,warmup_duration_s=tracker.warmup_duration,
                 trajectory_name=route['name'] if route else 'S-curve',
                 trajectory_id=route.get('id') if route else None,
                 trajectory_file=str(args.path_file.resolve()) if args.path_file else None,
                 terminal_controller=effective_terminal,
                 terminal_min_command_mps=.28 if effective_terminal=='predictive' else .15,
                 terminal_speed_floor_distance_m=.55 if effective_terminal=='predictive' else None,
                 terminal_prediction_seconds=tracker.prediction_seconds if natural_mode else (.25 if effective_terminal=='predictive' else None),
                 terminal_rest_margin_m=.045 if effective_terminal=='predictive' else None,
                 waypoint_horizon_frames=44 if args.planner_mode=='waypoints' else None,
                 waypoint_gt_xy_context_alignment=args.planner_mode=='waypoints',
                 cruise_mean_speed_mps=float(np.mean(np.linalg.norm(arrays['qvel'][cruise,:2],axis=1))) if cruise.any() else None,
                 minimum_root_height_m=float(arrays['qpos'][:,2].min()),
                 planner_mean_wall_seconds=float(np.mean(sonic.timings)),
                 nominal_speed_mps=.6,lookahead_m=.8,frequency_hz=50,initial_lateral_offset_m=args.offset,
                 backend='MuJoCo free-base dynamics + official SONIC ONNX encoder/decoder/planner, CPU',
                 quaternion_order='wxyz',joint_order='MuJoCo; action and proprioception use IsaacLab ORDER',
                 phase_names=['warmup','tracking','braking','idle','heading_alignment','terminal_braking'],
                 model_sha256={str(f.relative_to(DEPLOY)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [
                     DEPLOY/'policy/release/model_encoder.onnx',DEPLOY/'policy/release/model_decoder.onnx',
                     DEPLOY/'planner/target_vel/V2/planner_sonic.onnx']})
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
