import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from trajectory_tracking.collect import DT, ORDER, PathTracker, PrecisionTracker, NaturalTracker, Sonic, sample
from trajectory_tracking.arm_export import soften,DEFAULT,ARM_JOINTS,LIMITS,RETAIN
from trajectory_tracking.generate_routes import resample,corner,hairpin


class TrackerTests(unittest.TestCase):
    def test_non_x_monotone_routes_and_rotated_terminal_heading(self):
        left=PrecisionTracker(path_xy=resample(corner(1)))
        self.assertAlmostEqual(left.goal_heading,np.pi/2)
        left.last_s=left.s[-1]-.14;left.filtered_closing_speed=.4
        result=left.command(50,left.path[-1]-[0,.14],np.pi/2,np.array([0,.4]))
        self.assertEqual(result[-1],3)
        back=PathTracker(path_xy=resample(hairpin()))
        self.assertAlmostEqual(abs(back.goal_heading),np.pi)
        self.assertTrue(np.any(np.diff(back.path[:,0])<0))

    def test_precision_terminal_motion_is_bounded_and_never_restarts_pursuit(self):
        tracker=PrecisionTracker()
        tracker.last_s=tracker.s[-1]-.5
        result=tracker.command(50,tracker.path[-1]-[.3,0],0.,np.zeros(2))
        self.assertEqual(result[0],.28)
        result=tracker.command(51,tracker.path[-1]-[.17,0],0.,np.zeros(2))
        self.assertEqual(result[-1],5)
        self.assertIsNotNone(tracker.arrived_since)
        result=tracker.command(52.1,tracker.path[-1]-[.17,0],0.,np.zeros(2))
        self.assertEqual(result[-1],3)
        result=tracker.command(53,tracker.path[-1]-[.4,0],0.,np.zeros(2))
        self.assertEqual(result[2],0)

    def test_precision_predicts_coast_and_stops_before_goal(self):
        tracker=PrecisionTracker()
        tracker.last_s=tracker.s[-1]-.14
        tracker.filtered_closing_speed=.4
        result=tracker.command(50,tracker.path[-1]-[.14,0],0.,np.array([.4,0]))
        self.assertEqual(result[-1],3)
        self.assertEqual(result[0],0)

    def test_offset_correction_and_rate_limits(self):
        tracker=PathTracker()
        for k in range(200):
            v,h,mode,e,s,point,phase=tracker.command(2+k*.02,np.array([0,.35]))
            self.assertLessEqual(v,.6+1e-9)
        self.assertLess(h,0)
        self.assertAlmostEqual(e,.35)
        self.assertAlmostEqual(np.linalg.norm(point-[.8,0]),0)

    def test_skip_warmup_uses_the_normal_tracking_ramp_from_first_tick(self):
        tracker = PrecisionTracker(skip_warmup=True)

        speed, heading, mode, _, _, _, phase = tracker.command(0., tracker.path[0], np.pi)

        self.assertEqual((speed, heading, mode, phase), (.20 * DT, 0., 1, 1))
        self.assertAlmostEqual(tracker.command(DT, tracker.path[0], np.pi)[0], .40 * DT)

    def test_terminal_idle_is_latched(self):
        tracker=PathTracker()
        tracker.last_s=tracker.s[-1]-.1
        *_,phase=tracker.command(60,tracker.path[-1]-[.1,0])
        self.assertEqual(phase,3)
        v,h,mode,*_=tracker.command(61,tracker.path[-1]+[.4,.1])
        self.assertEqual(mode,0)

    def test_position_latch_before_heading_acceptance(self):
        tracker=PathTracker(arrival_radius=.30)
        tracker.last_s=tracker.s[-1]-.2
        command=tracker.command(60,tracker.path[-1]-[.2,0],np.deg2rad(40))
        self.assertEqual(command[-1],4)
        self.assertIsNotNone(tracker.arrived_since)
        # Drift outside 0.30 m cannot restart endpoint pursuit.
        command=tracker.command(61,tracker.path[-1]+[.5,.2],np.deg2rad(30))
        self.assertEqual(command[-1],4)
        self.assertAlmostEqual(tracker.goal_heading,0)
        command=tracker.command(62,tracker.path[-1]+[.5,.2],np.deg2rad(14))
        self.assertEqual(command[2],0)
        self.assertEqual(command[-1],3)

    def test_18cm_trigger_not_30cm(self):
        tracker=PathTracker(arrival_radius=.18)
        tracker.last_s=tracker.s[-1]-.25
        tracker.command(60,tracker.path[-1]-[.25,0],0.)
        self.assertIsNone(tracker.arrived_since)
        self.assertAlmostEqual(tracker.v,.15)
        tracker.command(61,tracker.path[-1]-[.17,0],0.)
        self.assertEqual(tracker.arrived_since,61)
        tracker.command(62,tracker.path[-1]-[.25,0],0.)
        self.assertEqual(tracker.idle_since,61)

    def test_cosine_braking(self):
        tracker=PathTracker()
        self.assertAlmostEqual(tracker.cosine_speed(1.2),.6)
        self.assertAlmostEqual(tracker.cosine_speed(.75),.375)
        self.assertAlmostEqual(tracker.cosine_speed(.3),.15)
        self.assertGreaterEqual(tracker.cosine_speed(-1),.15)

    def test_waypoints_use_30hz_terminal_token_and_world_height(self):
        tracker=PathTracker()
        pos,heading=tracker.waypoints(0,.6)
        np.testing.assert_allclose(pos[:,0],.6*np.arange(40,44)/30)
        np.testing.assert_allclose(pos[:,1],0)
        np.testing.assert_allclose(pos[:,2],.788740)
        np.testing.assert_allclose(heading,0)
        end,_=tracker.waypoints(tracker.s[-1]-.1,.15)
        np.testing.assert_allclose(end[:,:2],np.tile(tracker.path[-1],(4,1)))

    def test_arm_export_changes_only_arms_and_does_not_mutate_source(self):
        raw=np.zeros((5,36));raw[:,3]=1;raw[:,7:]=DEFAULT
        raw[:,7+ARM_JOINTS]+=np.linspace(-2,2,14)
        backup=raw.copy();out=soften(raw)
        np.testing.assert_array_equal(raw,backup)
        np.testing.assert_array_equal(out[:,:22],raw[:,:22])
        self.assertTrue(np.all(abs(out[:,7+ARM_JOINTS]-DEFAULT[ARM_JOINTS])<=RETAIN*LIMITS+1e-12))

    def test_encoder_uses_edited_arm_positions_and_velocities(self):
        sonic = Sonic.__new__(Sonic)
        sonic.plan = np.tile(np.r_[0, 0, .788740, 1, 0, 0, 0, DEFAULT], (18, 1))
        sonic.plan[:, 7] += np.linspace(0, .2, 18)
        sonic.plan[:, 7 + ARM_JOINTS[0]] += np.linspace(-1, 1, 18)
        sonic.frame = 2
        sonic.encoder = Mock()
        sonic.encoder.run.return_value = [np.zeros((1, 64), dtype=np.float32)]
        sonic.decoder_runner = Mock()
        robot = SimpleNamespace(qpos=sonic.plan[0].copy(), qvel=np.zeros(35))
        raw_plan = sonic.plan.copy()
        edited_joints = soften(raw_plan)[:, 7:]
        dq = np.diff(edited_joints, axis=0) / DT
        dq = np.vstack([dq, dq[-1]])
        indices = np.minimum(2 + 5 * np.arange(10), len(raw_plan) - 1)

        _, _, _, reference, observation, _ = sonic.act(robot)

        np.testing.assert_allclose(observation[4:294].reshape(10, 29), edited_joints[indices][:, ORDER])
        np.testing.assert_allclose(observation[294:584].reshape(10, 29), dq[indices][:, ORDER])
        np.testing.assert_array_equal(sonic.encoder.run.call_args.args[1]['obs_dict'][0], observation)
        np.testing.assert_array_equal(reference, raw_plan[2])
        np.testing.assert_array_equal(sonic.plan, raw_plan)

    def test_natural_tracker_preserves_initial_yaw_and_pivots_without_snap(self):
        tracker = NaturalTracker(initial_yaw=np.pi, initial_xy=(0., 0.))
        # Phase 1: segmented in-place turn (phase=4, mode=1), bounded to 35 deg per segment,
        # with zero translation feedback at the origin.
        v, h, mode, *_, phase = tracker.command(0.0, tracker.path[0], np.pi, np.zeros(2))
        self.assertEqual((mode, phase), (1, 4))
        self.assertAlmostEqual(v, 0.05)
        np.testing.assert_allclose(tracker.turn_move_vec, [0., 0.], atol=1e-9)
        delta_face = abs(np.arctan2(np.sin(tracker.facing_heading - np.pi), np.cos(tracker.facing_heading - np.pi)))
        self.assertLessEqual(delta_face, np.deg2rad(35) + 1e-6)
        # Displacing pelvis +X produces opposing -X drift feedback vector.
        tracker.command(0.02, tracker.path[0] + np.array([0.08, 0.0]), np.pi, np.zeros(2))
        self.assertLess(tracker.turn_move_vec[0], -0.5)
        # Must NOT exit to walking at 2.0 deg yaw error (threshold is strictly < 1.5 deg).
        for k in range(5):
            _, _, m_hold, *_, p_hold = tracker.command(1.0 + k * DT, tracker.path[0], np.deg2rad(2.0), np.zeros(2))
            self.assertEqual((m_hold, p_hold), (1, 4))
        # Once yaw error stays < 1.5 deg for 3 consecutive ticks, exits cleanly to Phase 2 walking.
        for k in range(2):
            _, _, _, *_, p_wait = tracker.command(1.2 + k * DT, tracker.path[0], np.deg2rad(1.0), np.zeros(2))
            self.assertEqual(p_wait, 4)
        v2, _, mode2, *_, phase2 = tracker.command(1.2 + 2 * DT, tracker.path[0], np.deg2rad(1.0), np.zeros(2))
        self.assertEqual((mode2, phase2), (1, 1))
        self.assertGreaterEqual(v2, 0.45)
        self.assertLess(tracker.turn_exit_yaw_error_deg, 1.5)

    def test_natural_tracker_shape_turn_plan_lifts_swing_foot_and_applies_drift_feedback(self):
        tracker = NaturalTracker(initial_yaw=np.pi, initial_xy=(0., 0.))
        tracker.pos_filt = np.array([0.08, -0.05])
        raw = np.tile(np.r_[0., 0., .788740, 0., 0., 0., 1., DEFAULT], (40, 1))
        # Simulate SONIC initiating a left-leg swing around frames 15..28.
        t_bell = np.sin(np.pi * np.clip((np.arange(40) - 12) / 18.0, 0., 1.)) ** 2
        raw[:, 7 + 3] = 0.25 + 0.35 * t_bell
        raw[:, 7 + 9] = 0.25
        backup = raw.copy()
        shaped = tracker.shape_turn_plan(raw, t_global=0.5, pos=np.array([0.08, -0.05]), actual_yaw=np.pi)
        np.testing.assert_array_equal(raw, backup)
        # Early swing enhancement lifts left knee higher & earlier while keeping ankle within limits.
        self.assertGreater(shaped[:, 7 + 3].max(), raw[:, 7 + 3].max() + 0.15)
        self.assertGreater(shaped[12, 7 + 3], raw[12, 7 + 3] + 0.05)
        self.assertGreaterEqual(shaped[:, 7 + 4].min(), -0.80 - 1e-9)
        self.assertLessEqual(shaped[:, 7 + 4].max(), 0.35 + 1e-9)
        # Pelvis XY drift tilts the root quaternion slightly without corrupting unit norm.
        np.testing.assert_allclose(np.linalg.norm(shaped[:, 3:7], axis=1), 1.0)
        self.assertFalse(np.allclose(shaped[:, 3:7], raw[:, 3:7]))

    def test_natural_tracker_shape_upright_plan_trims_pitch_without_mutating_input(self):
        tracker = NaturalTracker(initial_yaw=0., initial_xy=(0., 0.))
        raw = np.tile(np.r_[0., 0., .788740, 1., 0., 0., 0., DEFAULT], (20, 1))
        raw[:, 20] = 0.1
        backup = raw.copy()
        out = tracker.shape_upright_plan(raw, speed=0.6, is_turn=False)
        np.testing.assert_array_equal(raw, backup)
        np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)
        # Positive forward pitch trim (+0.11 rad) tilts root +Y quaternion component positively.
        self.assertGreater(out[0, 5], 0.04)
        self.assertLess(abs(out[:, 20]).max(), 0.08)

    def test_natural_tracker_virtually_extends_goal_tangent(self):
        tracker = NaturalTracker(path_xy=resample(corner(1)))
        tracker.last_s = tracker.s[-1] - 0.3
        tracker.heading = tracker.goal_heading
        tracker.facing_heading = tracker.goal_heading
        # Near the goal with lateral offset, heading stays close to goal_heading (no last-second swerve).
        pos = tracker.path[-1] - np.array([0.15, 0.30])
        for k in range(50):
            _, h, _, _, _, target, phase = tracker.command(20.0 + k * DT, pos, np.pi/2, np.array([0., 0.3]))
        self.assertEqual(phase, 2)
        self.assertGreater(target[1], tracker.path[-1, 1])
        self.assertLess(abs(np.arctan2(np.sin(h - tracker.goal_heading), np.cos(h - tracker.goal_heading))), np.deg2rad(22))

    def test_quaternion_sampling_handles_sign_and_endpoint(self):
        f=np.zeros((2,36));f[0,3]=1;f[1,3]=-1
        out=sample(f,np.array([0,.5,1,2]))
        np.testing.assert_allclose(np.linalg.norm(out[:,3:7],axis=1),1)
        np.testing.assert_allclose(abs(out[:,3]),1)


if __name__=='__main__':unittest.main()
