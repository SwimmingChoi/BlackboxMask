"""Optional Intel NPU sessions with an explicit, observable CPU fallback."""
import os
from pathlib import Path
from types import SimpleNamespace


class NPUVerificationError(RuntimeError):
    """NPU detections differed from the CPU reference during analysis."""


class NPUSession:
    def __init__(self, name, data, cpu_factory, strict=False):
        self.name = name
        self.cpu_factory = cpu_factory
        self.strict = strict
        self.cpu = None
        self.compiled = {}
        self.backend = "Intel NPU (준비 중)"
        self.reason = ""
        try:
            import openvino as ov
            self.core = ov.Core()
            if not any(d == "NPU" or d.startswith("NPU.") for d in self.core.available_devices):
                raise RuntimeError("Intel NPU 장치가 감지되지 않습니다. Windows NPU 드라이버를 확인하세요.")
            self.model = self.core.read_model(model=data)
            self.input_name = self.model.input(0).get_any_name()
            cache = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "BlackboxMask" / "npu-cache"
            cache.mkdir(parents=True, exist_ok=True)
            self.config = {"CACHE_DIR": str(cache)}
        except Exception as e:
            self._fallback(e)

    def _fallback(self, error):
        self.reason = str(error)
        if self.strict:
            if isinstance(error, NPUVerificationError):
                raise RuntimeError(
                    f"{self.name}: NPU 탐지 정확도 검사로 분석을 중단했습니다: {error}\n"
                    "현재 'Intel NPU 전용' 모드입니다. 추론 장치를 '자동'으로 바꾸면 "
                    "불일치 시 해당 모델을 CPU로 전환해 분석을 계속합니다.\n"
                    "'CPU'를 선택해 다시 분석할 수도 있습니다. OpenVINO 재설치는 필요하지 않습니다."
                ) from error
            raise RuntimeError(f"{self.name}: NPU 실행 실패: {error}\nInstall_NPU.cmd로 환경을 설치하고 Diagnose.cmd로 확인하세요.") from error
        self.cpu = self.cpu_factory()
        self.backend = "CPU"
        self.compiled.clear()

    def get_inputs(self):
        return self.cpu.get_inputs() if self.cpu else [SimpleNamespace(name=self.input_name)]

    def run(self, outputs, feed):
        if self.cpu:
            return self.cpu.run(outputs, feed)
        tensor = next(iter(feed.values()))
        try:
            shape = tuple(tensor.shape)
            if shape not in self.compiled:
                # Static input specialization supports older Intel NPUs too.
                model = self.model.clone()
                model.reshape({self.input_name: list(shape)})
                compiled = self.core.compile_model(model, "NPU", self.config)
                if len(self.compiled) >= 8:
                    self.compiled.clear()
                self.compiled[shape] = compiled
            compiled = self.compiled[shape]
            result = compiled([tensor])
            self.backend = "Intel NPU"
            # Preserve the ONNX output order consumed by the existing decoders.
            return [result[port].copy() for port in compiled.outputs]
        except Exception as e:
            self._fallback(e)
            return self.cpu.run(outputs, {self.cpu.get_inputs()[0].name: tensor})

    def status(self):
        return {"device": self.backend, "fallback_reason": self.reason}


class OpenVINOCPUSession:
    """OpenVINO CPU inference; any load/compile/run failure falls back to onnxruntime CPU."""

    def __init__(self, name, data, ort_factory, threads):
        self.name = name
        self.ort_factory = ort_factory
        self.ort = None
        self.compiled = {}
        self.reason = ""
        try:
            import openvino as ov
            self.core = ov.Core()
            self.model = self.core.read_model(model=data)
            self.input_name = self.model.input(0).get_any_name()
            # f32 고정: AMX/bf16 CPU에서 기본 정밀도가 낮아져 탐지가 달라지는 것을 막는다.
            self.config = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY",
                           "INFERENCE_NUM_THREADS": int(threads)}
        except Exception as e:
            self._fallback(e)

    def _fallback(self, error):
        self.reason = f"OpenVINO CPU 사용 불가, onnxruntime CPU로 실행: {error}"
        self.compiled.clear()
        self.ort = self.ort_factory()

    def _compile(self, shape):
        if shape not in self.compiled:
            # 입력 크기별 정적 컴파일(전체 프레임 / 타일). 동적 형상보다 빠르다.
            model = self.model.clone()
            model.reshape({self.input_name: list(shape)})
            if len(self.compiled) >= 8:
                self.compiled.clear()
            self.compiled[shape] = self.core.compile_model(model, "CPU", self.config)
        return self.compiled[shape]

    def get_inputs(self):
        return self.ort.get_inputs() if self.ort else [SimpleNamespace(name=self.input_name)]

    def run(self, outputs, feed):
        if self.ort:
            return self.ort.run(outputs, feed)
        tensor = next(iter(feed.values()))
        try:
            compiled = self._compile(tuple(tensor.shape))
            result = compiled([tensor])
            return [result[port].copy() for port in compiled.outputs]
        except Exception as e:
            self._fallback(e)
            return self.ort.run(outputs, {self.ort.get_inputs()[0].name: tensor})

    def status(self):
        return {"device": "CPU" if self.ort else "CPU (OpenVINO)", "fallback_reason": self.reason}
