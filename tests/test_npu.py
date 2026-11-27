"""Device dispatch tests runnable without video or NPU dependencies."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import NPUSession, NPUVerificationError, OpenVINOCPUSession


class Array:
    shape = (1, 3, 32, 32)
    def copy(self):
        return self


class Model:
    def input(self, index):
        return SimpleNamespace(get_any_name=lambda: "images")
    def clone(self):
        return self
    def reshape(self, shape):
        self.shape = shape


class NPUTests(unittest.TestCase):
    def fake_core(self, devices=("NPU",), compile_error=False, infer_error=False):
        self.compiles = 0
        self.tensor = Array()
        class Compiled:
            outputs = ("output",)
            def __call__(inner, inputs):
                if infer_error:
                    raise RuntimeError("device lost during inference")
                return {"output": self.tensor}
        def compile_model(model, device, config):
            self.compiles += 1
            self.assertEqual(device, "NPU")
            if compile_error:
                raise RuntimeError("unsupported operator")
            return Compiled()
        return SimpleNamespace(available_devices=devices, read_model=lambda **kw: Model(), compile_model=compile_model)

    def cpu_factory(self):
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="cpu_input")],
                               run=lambda outputs, feed: list(feed.values()))

    def session(self, core, strict=False):
        with patch.dict(sys.modules, {"openvino": SimpleNamespace(Core=lambda: core)}), patch.object(Path, "mkdir"):
            return NPUSession("test.onnx", b"model", self.cpu_factory, strict)

    def test_npu_dispatch_and_shape_reuse(self):
        session = self.session(self.fake_core(), strict=True)
        self.assertEqual(session.get_inputs()[0].name, "images")
        for _ in range(2):
            self.assertEqual(session.run(None, {"images": self.tensor}), [self.tensor])
        self.assertEqual(self.compiles, 1)
        self.assertEqual(session.status()["device"], "Intel NPU")

    def test_missing_device_auto_falls_back(self):
        session = self.session(self.fake_core(devices=("CPU",)))
        self.assertEqual(session.status()["device"], "CPU")
        self.assertIn("감지", session.status()["fallback_reason"])

    def test_missing_device_strict_stops(self):
        with self.assertRaisesRegex(RuntimeError, "NPU 실행 실패"):
            self.session(self.fake_core(devices=("CPU",)), strict=True)

    def test_accuracy_mismatch_explains_auto_mode_instead_of_reinstall(self):
        session = self.session(self.fake_core(), strict=True)
        with self.assertRaises(RuntimeError) as raised:
            session._fallback(NPUVerificationError('NPU/CPU 탐지 불일치'))
        self.assertIn('자동', str(raised.exception))
        self.assertNotIn('Install_NPU.cmd', str(raised.exception))

    def test_accuracy_mismatch_auto_switches_to_cpu(self):
        session = self.session(self.fake_core())
        session._fallback(NPUVerificationError('NPU/CPU 탐지 불일치'))
        self.assertEqual(session.status()['device'], 'CPU')
        self.assertIn('불일치', session.status()['fallback_reason'])

    def test_compile_failure_auto_falls_back_and_remaps_input(self):
        session = self.session(self.fake_core(compile_error=True))
        self.assertEqual(session.run(None, {"images": self.tensor}), [self.tensor])
        self.assertEqual(session.status()["device"], "CPU")
        self.assertIn("unsupported operator", session.status()["fallback_reason"])
        self.assertEqual(session.get_inputs()[0].name, "cpu_input")

    def test_compile_failure_strict_stops(self):
        session = self.session(self.fake_core(compile_error=True), strict=True)
        with self.assertRaisesRegex(RuntimeError, "unsupported operator"):
            session.run(None, {"images": self.tensor})

    def test_inference_failure_auto_stays_on_cpu(self):
        session = self.session(self.fake_core(infer_error=True))
        for _ in range(2):
            self.assertEqual(session.run(None, {"images": self.tensor}), [self.tensor])
        self.assertEqual(self.compiles, 1)
        self.assertIn("device lost", session.status()["fallback_reason"])

    def test_missing_openvino_auto_and_strict(self):
        with patch.dict(sys.modules, {"openvino": None}):
            session = NPUSession("test.onnx", b"model", self.cpu_factory)
            self.assertEqual(session.status()["device"], "CPU")
            with self.assertRaisesRegex(RuntimeError, "NPU 실행 실패"):
                NPUSession("test.onnx", b"model", self.cpu_factory, strict=True)


class OpenVINOCPUTests(unittest.TestCase):
    def setUp(self):
        self.tensor = Array()
        self.compiled = []

    def fake_core(self, compile_error=False):
        test = self
        class Compiled:
            outputs = ("output",)
            def __call__(inner, inputs):
                return {"output": test.tensor}
        def compile_model(model, device, config):
            if compile_error:
                raise RuntimeError("cpu compile failed")
            test.compiled.append((device, config))
            return Compiled()
        def read_model(model):
            test.assertIsInstance(model, bytes)  # 한글 경로 문제를 피하려고 경로가 아닌 바이트로 읽는다
            return Model()
        return SimpleNamespace(read_model=read_model, compile_model=compile_model)

    def ort_factory(self):
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="ort_input")],
                               run=lambda outputs, feed: ["ort"])

    def session(self, core):
        with patch.dict(sys.modules, {"openvino": SimpleNamespace(Core=lambda: core)}):
            return OpenVINOCPUSession("test.onnx", b"model", self.ort_factory, 4)

    def test_openvino_cpu_f32_and_shape_reuse(self):
        session = self.session(self.fake_core())
        for _ in range(2):
            self.assertEqual(session.run(None, {"images": self.tensor}), [self.tensor])
        self.assertEqual(len(self.compiled), 1)
        device, config = self.compiled[0]
        self.assertEqual(device, "CPU")
        self.assertEqual(config["INFERENCE_PRECISION_HINT"], "f32")
        self.assertEqual(config["INFERENCE_NUM_THREADS"], 4)
        self.assertEqual(session.status()["device"], "CPU (OpenVINO)")

    def test_compile_failure_falls_back_to_onnxruntime(self):
        session = self.session(self.fake_core(compile_error=True))
        self.assertEqual(session.run(None, {"images": self.tensor}), ["ort"])
        self.assertEqual(session.status()["device"], "CPU")
        self.assertIn("cpu compile failed", session.status()["fallback_reason"])
        self.assertEqual(session.get_inputs()[0].name, "ort_input")

    def test_missing_openvino_uses_onnxruntime(self):
        with patch.dict(sys.modules, {"openvino": None}):
            session = OpenVINOCPUSession("test.onnx", b"model", self.ort_factory, 4)
        self.assertEqual(session.run(None, {"images": self.tensor}), ["ort"])
        self.assertEqual(session.status()["device"], "CPU")


if __name__ == "__main__":
    unittest.main()
