"""Exercise the deployed entry point without starting ROS or publishing commands."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

PKG = Path(__file__).resolve().parents[1]


class PolicySelectionTests(unittest.TestCase):
    def select(self, **params):
        ros = Mock()
        ros.get_param.side_effect = lambda key, default: params.get(key[1:], default)
        packages = Mock()
        packages.RosPack.return_value.get_path.return_value = str(PKG)
        node = Mock()
        modules = {
            "rospy": ros,
            "rospkg": packages,
            "sru_nav_go2.navigation_policy_node": node,
        }
        paths = [str(PKG / "src"), *sys.path]
        with patch.dict(sys.modules, modules), patch.object(sys, "path", paths):
            runpy.run_path(str(PKG / "scripts/sru_nav_node"), run_name="__main__")
        node.NavigationPolicyNode.assert_called_once()
        return node.NavigationPolicyNode.call_args.kwargs

    def test_default_and_rollbacks(self):
        for settings, filename in [
            ({}, "nav_policy_go2_scratch_v1.onnx"),
            ({"go2_policy": "go2_scratch_v1"}, "nav_policy_go2_scratch_v1.onnx"),
            ({"go2_policy": "landing_v3"}, "nav_policy_landing_v3.onnx"),
            ({"go2_policy": "landing_v4"}, "nav_policy_landing_v4.onnx"),
            ({"go2_policy": "landing_v2"}, "nav_policy_landing_v2.onnx"),
            ({"go2_policy": "recovery"}, "nav_policy_recovery.onnx"),
            ({"go2_policy": "steady980"}, "nav_policy_recovery.onnx"),
            ({"go2_policy": "landing"}, "nav_policy_landing.onnx"),
            ({"go2_policy": "r65"}, "nav_policy_r65.onnx"),
            ({"original_policy": True, "go2_policy": "r65"}, "nav_policy.onnx"),
        ]:
            with self.subTest(settings=settings):
                kwargs = self.select(**settings)
                self.assertEqual(
                    Path(kwargs["policy_model_path"]), PKG / "models" / filename
                )
                self.assertEqual(
                    kwargs["original_policy"], filename == "nav_policy.onnx"
                )
                scratch = filename == "nav_policy_go2_scratch_v1.onnx"
                encoder = "vae_encoder_go2_scratch_v1.onnx" if scratch else "vae_encoder.onnx"
                self.assertEqual(Path(kwargs["preprocess_model_path"]).name, encoder)
                fast = scratch or filename in ("nav_policy_landing_v3.onnx", "nav_policy_landing_v4.onnx")
                self.assertEqual(kwargs["policy_scale"], [2.1 if scratch else 1.5 if fast else 0.8, 0.27, 0.9])
                self.assertEqual(kwargs["flat_ceiling"], fast and not scratch)

    def test_flat_ceiling_keeps_everything_below_it(self):
        with patch.object(sys, "path", [str(PKG / "src"), *sys.path]):
            from sru_nav_go2.ceiling import RAYS, flatten_ceiling
        level = [0.0, 0.0, -1.0]
        rise = RAYS[..., 2]
        wall = np.full((1296, 1600), 2.0, np.float32)  # Odin image, wall 2 m ahead
        seen = flatten_ceiling(wall, level)
        self.assertEqual(seen.shape, (40, 64))
        np.testing.assert_allclose(seen, 2.0, atol=1e-5)
        holes = flatten_ceiling(np.zeros((480, 640), np.float32), level)
        self.assertTrue((holes[rise <= 0] == 0).all())
        np.testing.assert_allclose((holes * rise)[holes > 0], 2.5, atol=1e-4)
        far = flatten_ceiling(np.full((480, 640), 7.0, np.float32), level)
        np.testing.assert_allclose(far[rise * 7.0 <= 1.8], 7.0, atol=1e-5)
        self.assertTrue((far[rise * 7.0 > 1.81] != 7.0).any())
        nose_up = [-np.sin(0.3), 0.0, -np.cos(0.3)]
        self.assertGreater((flatten_ceiling(np.zeros((480, 640), np.float32), nose_up) > 0).sum(),
                           (holes > 0).sum())

    def test_pool_keeps_thin_obstacles_and_fills_holes(self):
        with patch.object(sys, "path", [str(PKG / "src"), *sys.path]):
            from sru_nav_go2.depth_pool import pool
        far = np.full((1296, 1600), 5.0, np.float32)
        far[:, ::3] = 0.0  # missing columns do not reach the network
        np.testing.assert_allclose(pool(far), 5.0)
        far[:, 805:815] = 1.0  # a 5 cm post at 4 m covers two fifths of one cell
        self.assertAlmostEqual(float(pool(far)[20, 32]), 1.0)
        self.assertTrue((pool(np.full((480, 640), 12.0, np.float32)) == 0).all())
        self.assertEqual(pool(np.full((480, 640), np.nan, np.float32)).shape, (40, 64))

    def test_unknown_variant_and_conflicting_custom_model_are_rejected(self):
        with self.assertRaises(ValueError):
            self.select(go2_policy="typo")
        with self.assertRaises(ValueError):
            self.select(original_policy=True, policy_model_path="custom.onnx")
        with self.assertRaises(SystemExit):
            self.select(policy_model_path=str(PKG / "models" / "missing.onnx"))


if __name__ == "__main__":
    unittest.main()
