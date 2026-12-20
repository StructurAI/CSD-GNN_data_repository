"""Exercise protocol control flow without changing real GPU settings."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

import run_pipeline
from config import SETTINGS, TIMING
from Scr.expriments import experiment as exp
from Scr.expriments import gpu_protocol as gp
from Scr.expriments import kernels as k


class TestGpuSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.device = torch.device("cuda:1")
        device = patch.object(gp, "NvidiaDevice")
        self.factory = device.start()
        self.addCleanup(device.stop)
        self.gpu = self.factory.return_value
        self.gpu.pci_id = "0000:02:00.0"
        self.gpu.sample.return_value = dict(core_mhz=1950, temperature_c=65, clock_event_mask=0)
        name = patch.object(torch.cuda, "get_device_name", return_value="Test GPU")
        name.start()
        self.addCleanup(name.stop)

    def session(self, requested=(1950, 1980)):
        return gp.gpu_session(self.device, requested, 0.01, self.path)

    def test_interrupted_split_resets_once(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.session():
                raise KeyboardInterrupt
        self.factory.assert_called_once_with(self.device)
        self.gpu.lock.assert_called_once_with(1950, 1980)
        self.gpu.reset.assert_called_once_with()
        self.gpu.close.assert_called_once_with()

    def test_failed_lock_never_resets_external_clocks(self):
        self.gpu.lock.side_effect = RuntimeError("permission denied")
        with self.assertRaisesRegex(RuntimeError, "permission denied"):
            with self.session():
                self.fail("must not start an uncontrolled benchmark")
        self.gpu.reset.assert_not_called()
        self.gpu.close.assert_called_once_with()

    def test_monitor_only_and_cpu_do_not_touch_clocks(self):
        with self.session(None) as (meta, trace):
            self.assertEqual(meta["policy"], "unchanged")
        self.gpu.lock.assert_not_called()
        self.gpu.reset.assert_not_called()
        self.factory.reset_mock()
        cpu = torch.device("cpu")
        with gp.gpu_session(cpu, None, 1, self.path) as (meta, trace):
            self.assertIsNone(trace)
        with self.assertRaisesRegex(RuntimeError, "CPU"):
            with gp.gpu_session(cpu, (1950, 1980), 1, self.path):
                self.fail()
        self.factory.assert_not_called()

    def test_missing_driver(self):
        self.factory.side_effect = OSError("no NVML")
        with self.assertWarns(UserWarning):
            with self.session(None) as (meta, trace):
                self.assertIsNone(trace)
                self.assertIn("no NVML", meta["monitor_error"])
        with self.assertRaises(RuntimeError):
            with self.session():
                self.fail()

    def test_checked_range_uses_measurement_samples_only(self):
        with self.assertWarnsRegex(UserWarning, "not verified"):
            with self.session() as (meta, trace):
                trace.rows.extend([
                    dict(elapsed_s=1, phase="warmup", core_mhz=210, temperature_c=40, clock_event_mask=0),
                    dict(elapsed_s=2, phase="solves", core_mhz=1800, temperature_c=84, clock_event_mask=32),
                ])
        self.assertTrue(meta["reset_to_default"])
        self.assertFalse(meta["sampled_range_verified"])
        self.assertEqual(meta["out_of_range_samples"], 1)
        self.assertEqual(meta["min_core_mhz"], 1800)
        self.assertEqual(meta["thermal_event_samples"], 1)
        self.assertTrue((self.path / "gpu_telemetry.csv").is_file())


class TestFairWarmup(unittest.TestCase):
    def test_rotation_balances_every_position(self):
        names = list(SETTINGS["methods"])
        with patch.dict(TIMING, rotate_method_order=True):
            orders = [
                [name for name, _ in exp.ordered_candidates(SETTINGS["methods"], i)]
                for i in range(len(names))
            ]
        for position in zip(*orders):
            self.assertCountEqual(position, names)
        with patch.dict(TIMING, rotate_method_order=False):
            self.assertEqual(exp.ordered_candidates(SETTINGS["methods"], 2),
                             list(SETTINGS["methods"].items()))

    def test_forward_options_only_to_experiments(self):
        with patch.object(run_pipeline, "run_stage") as stage:
            run_pipeline.main(["all", "--gpu-clock-mhz", "1950", "1980"])
        experiments = [c.args for c in stage.call_args_list if c.args[0] == "experiment"]
        self.assertEqual([a[3] for a in experiments], list(SETTINGS["datasets"]))
        for call in stage.call_args_list:
            if call.args[0] == "experiment":
                self.assertEqual(call.args[-3:], ("--gpu-clock-mhz", "1950", "1980"))
            else:
                self.assertNotIn("--gpu-clock-mhz", call.args)

    def test_cpu_and_empty(self):
        with patch.object(k, "DEVICE", torch.device("cpu")):
            self.assertEqual(exp.warm_up([object()], {}, "iid")["status"], "cpu")
        with patch.object(k, "DEVICE", torch.device("cuda")):
            self.assertEqual(exp.warm_up([], {}, "iid")["status"], "empty")

    def test_all_paths_warmed_on_same_cases_without_measured_rows(self):
        methods = {"jacobi": "J", "amg": "AMG", "graph": "G"}
        models = {"graph": dict(flat_graph_model=False)}
        entries = [(i, i, (object(),)) for i in range(4)]
        matrix, rhs = torch.eye(2), torch.ones(2)

        def assemble(entry, split, timings):
            timings["assemble_batch_wall_time_s"] = 0.1
            return matrix, rhs

        def infer(model, inputs):
            return dict(factors={e[0]: e[0] for e in inputs}, batch_samples=len(inputs),
                        graph_prep_time=1, model_forward_time=2, output_staging_time=3)

        cap = dict(diagonal_capped_count=0, diagonal_clamped_count=0)
        with (
            patch.dict(TIMING, gpu_warmup_seconds=0, warmup_cases=2),
            patch.dict(SETTINGS, methods=methods),
            patch.object(k, "DEVICE", torch.device("cuda")),
            patch.object(k, "_cleanup_runtime_state"),
            patch.object(k, "_synchronize_device"),
            patch.object(k, "_entry_free_dofs", side_effect=lambda e: e[0]),
            patch.object(k, "run_batched_model_inference", side_effect=infer) as forward,
            patch.object(k, "pcg_with_tolerance", return_value=(3, 0, 0, True, "tolerance_reached")) as pcg,
            patch.object(exp, "assemble_case", side_effect=assemble),
            patch.object(exp, "classical", return_value=exp.Operator()) as classical,
            patch.object(exp, "materialize", return_value=(exp.Operator(), cap)) as materialize,
            patch.object(exp, "record_method") as measured,
        ):
            report = exp.warm_up(entries, models, "iid")
            self.assertEqual(report["sample_ids"], [1, 3])
            self.assertEqual(report["pcg_iterations"], {m: [3, 3] for m in methods})
            self.assertEqual(pcg.call_count, 6)
            self.assertEqual(classical.call_count, 2)
            self.assertEqual([c.args[0] for c in materialize.call_args_list], [1, 3])
            measured.assert_not_called()
            fresh = exp.predict_all(entries, models, "iid")
            self.assertEqual(forward.call_count, 2)
            self.assertEqual(len(fresh["graph"]["factors"]), 4)
            exp.run_case(entries[0], fresh, (MagicMock(), MagicMock()), "iid")
            self.assertEqual(measured.call_count, 3)

    def test_warmup_limit_does_not_change_measured_pcg(self):
        a = torch.diag(torch.tensor([1., 2.], dtype=torch.float64))
        b = torch.ones(2, dtype=a.dtype)
        with patch.object(k, "DEVICE", torch.device("cpu")):
            short = k.pcg_with_tolerance(a, b, lambda x: x, 1e-12, warmup_limit=1)
            full = k.pcg_with_tolerance(a, b, lambda x: x, 1e-12)
        self.assertEqual((short[0], short[-1]), (1, "warmup_limit"))
        self.assertEqual((full[0], full[-1]), (2, "tolerance_reached"))
