"""Synthetic checks for the S600 basket model and shared controller integration."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from rtc_piper.control import check_teach_mode, prepare
from rtc_piper.observations import CaptureBank, NotReady
from rtc_piper.policy import Timeline
from s600 import bundle, replay
from s600.serve import BpuPolicy, camera_inputs
from s600.settings import ROOT, control_settings, home_state, load


class S600Tests(unittest.TestCase):
    def setUp(self):
        self.board = load(ROOT / 's600/config.example.json')
        self.settings = control_settings(self.board)
        self.home = np.asarray(home_state(self.board))

    def test_clockwise_third_image_and_physical_policy_contract(self):
        red = np.zeros((224, 224, 3), np.uint8)
        red[0, 0] = (220, 3, 7)
        obs = dict(cam0=red, cam1=red, cam2=red, state=self.home, prompt='synthetic task',
                   request_id=25, observed_at=1.1)
        frames = dict(camera_inputs(obs))
        self.assertEqual(list(frames), ['cam1', 'cam0', 'cam2'])
        np.testing.assert_array_equal(frames['cam2'][0, -1], red[0, 0])
        np.testing.assert_array_equal(frames['cam0'][0, 0], red[0, 0])

        def infer(payload, reset):
            self.assertTrue(reset)
            np.testing.assert_array_equal(payload['observation.images.cam2'][0, -1], red[0, 0, ::-1])
            return {'actions': np.zeros((50, 7))}

        result = BpuPolicy(SimpleNamespace(infer=infer)).infer(obs)
        self.assertEqual(result['actions'].shape, (50, 7))
        self.assertEqual((result['request_id'], result['observed_at']), (25, 1.1))

    def test_capture_bank_requires_third_camera_and_aligns_states(self):
        images = np.zeros((2, 2, 3), dtype=np.uint8)
        bank = CaptureBank(('cam0', 'cam1', 'cam2'))
        for channel, time in [('cam0', 1), ('cam1', 1.011)]:
            bank.image(channel, time, time+.005, images)
        for source, size in [('j12', 2), ('j34', 2), ('j56', 2), ('grip', 1)]:
            bank.state(source, 1.005, np.zeros(size))
        with self.assertRaises(NotReady):
            bank.observation(1.1)
        bank.image('cam2', 1.02, 1.025, images)
        self.assertEqual(list(bank.observation(1.1).images), ['cam0', 'cam1', 'cam2'])

    def test_rtc_reference_does_not_extend_execution_or_disable_expiry(self):
        timeline = Timeline(ROOT, self.settings, 0, initial_action=self.home)
        actions = np.tile(self.home, (50, 1))
        timeline.enqueue(actions, .1, .25)
        self.assertEqual(timeline.smoothing_horizon, 34)
        self.assertIsNotNone(timeline.target(.699))
        self.assertIsNone(timeline.target(.701))
        with self.assertRaisesRegex(RuntimeError, 'expired'):
            timeline.enqueue(actions, .7, .951)
        self.assertEqual(self.settings['policy_joint_speed_deg_s'], [60, 60, 60, 90, 90, 90])

    def test_teaching_blocks_before_guard_arms(self):
        def arm(mode, teach):
            return SimpleNamespace(arm=SimpleNamespace(
                get_arm_status=lambda: SimpleNamespace(msg=SimpleNamespace(ctrl_mode=mode, teach_status=teach))))
        for mode, teach in [(2, 1), (0, 1), (0, 3)]:
            with self.assertRaisesRegex(RuntimeError, '拖动示教'):
                prepare(arm(mode, teach), None, None, None, None, self.settings)
        check_teach_mode(arm(0, 2))

    def test_bundle_rejects_corruption_and_keeps_relative_model_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            for name in ('compile_performance', 'model_002000', 'tokenizers'):
                (work / name).mkdir()
            for role in bundle.ROLES.values():
                (work / 'compile_performance' / f'model_002000{role}w8.hbm').write_bytes(b'mock')
            (work / 'model_002000/tokenizer.model').write_bytes(b'mock')
            (work / 'norm_stats.json').write_text('{}')
            (work / 'basket_samples.npz').write_bytes(b'mock')
            (work / 'runtime_basket_template.json').write_text(json.dumps({'model': {}}))
            for name in bundle.TOKENIZERS:
                (work / 'tokenizers' / name).write_text('{}')
            output = work / 'bundle'
            bundle.assemble(work, work / 'tokenizers', output)
            bundle.verify(output)
            runtime = json.loads((output / 'runtime.json').read_text())
            self.assertEqual(runtime['model']['work_path'], '.')
            (output / 'tokenizer.model').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                bundle.verify(output)

    def test_replay_measures_handoffs_with_original_caps(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'synthetic.npz'
            captures = np.arange(12)*5/30
            actions = np.tile(self.home,(12, 50, 1))
            actions[:, :, 0] += np.sin(np.arange(12))[:, None]*.05
            np.savez(path, capture_times=captures, arrival_times=captures+.2, raw_actions=actions)
            result = replay.measure(path, self.settings, self.home)
        self.assertEqual(result['handoffs'], 11)
        self.assertIsNone(result['prefix_exhausted_at_s'])
        self.assertTrue(result['execution_expiry_verified'])

    def test_replay_does_not_resume_after_prefix_expires(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'gap.npz'
            captures = np.arange(12)*5/30
            captures[6:] += 1
            actions = np.tile(self.home,(12, 50, 1))
            np.savez(path, capture_times=captures, arrival_times=captures+.2, raw_actions=actions)
            result = replay.measure(path, self.settings, self.home)
        self.assertEqual(result['handoffs'], 5)
        self.assertGreater(result['prefix_exhausted_at_s'], captures[5])
        self.assertLess(result['prefix_exhausted_at_s'], captures[6])


if __name__ == '__main__':
    unittest.main()
