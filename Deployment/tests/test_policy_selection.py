"""Exercise the deployed entry point without starting ROS or publishing commands."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
            ({}, "nav_policy_landing_v3.onnx"),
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
                fast = filename in ("nav_policy_landing_v3.onnx", "nav_policy_landing_v4.onnx")
                self.assertEqual(kwargs["policy_scale"], [1.5 if fast else 0.8, 0.27, 0.9])

    def test_unknown_variant_and_conflicting_custom_model_are_rejected(self):
        with self.assertRaises(ValueError):
            self.select(go2_policy="typo")
        with self.assertRaises(ValueError):
            self.select(original_policy=True, policy_model_path="custom.onnx")
        with self.assertRaises(SystemExit):
            self.select(policy_model_path=str(PKG / "models" / "missing.onnx"))


if __name__ == "__main__":
    unittest.main()
