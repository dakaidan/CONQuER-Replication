import os
import json
import tempfile
import subprocess
import shutil
import numpy as np
from typing import List, Optional, Union, Dict, Tuple, Any
import time

# Resolve the best available directory for high-speed I/O
def _get_dir() -> Optional[str]:
    conquer_tmp = os.environ.get("CONQUER_TMPDIR")
    if conquer_tmp:
        tmp_dir = os.path.join(conquer_tmp, f"conquer_artifacts_{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)
        return tmp_dir

    if os.path.exists("/dev/shm"):
        return "/dev/shm"
    if os.path.exists("/tmp"):
        tmp_dir = os.path.join("/tmp", f"conquer_artifacts_{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)
        return tmp_dir
    raise RuntimeError("No suitable directory found for ConQuER artifacts. Requires /dev/shm or /tmp.")

# Global cache to reuse disk files loaded into memory/tmp
# Maps: "absolute_file_path_mtime" -> "tmp_path"
_TMP_CACHE: Dict[str, str] = {}

def _cache_file_to_tmp(filepath: str, suffix: str = "") -> str:
    """Copies a physical disk file to the fast temp directory and caches the path."""
    abs_path = os.path.abspath(filepath)
    mtime = os.path.getmtime(abs_path)
    cache_key = f"{abs_path}_{mtime}"

    # Return cached temporary file if it already exists
    if cache_key in _TMP_CACHE and os.path.exists(_TMP_CACHE[cache_key]):
        return _TMP_CACHE[cache_key]

    fd, tmp_path = tempfile.mkstemp(suffix=suffix, dir=_get_dir())
    os.close(fd)
    shutil.copy2(abs_path, tmp_path)

    _TMP_CACHE[cache_key] = tmp_path
    return tmp_path

class ConquerArtifact:
    """
    A thin wrapper around a temporary file.
    It can be initialized from raw string/bytes in memory, or by caching an existing file.
    """
    def __init__(self, content: Union[str, bytes, None] = None, filepath: Optional[str] = None, suffix: str = ".txt"):
        self.is_owner = False

        if filepath is not None and os.path.exists(filepath):
            self.path = _cache_file_to_tmp(filepath, suffix=suffix)
        else:
            self.is_owner = True
            fd, self.path = tempfile.mkstemp(suffix=suffix, dir=_get_dir())

            if content is not None:
                with os.fdopen(fd, 'wb') as f:
                    if isinstance(content, str):
                        f.write(content.encode('utf-8'))
                    else:
                        f.write(content)
            else:
                os.close(fd)

    def read(self) -> str:
        with open(self.path, 'r', encoding='utf-8') as f:
            return f.read()

    def __str__(self) -> str:
        return self.read()

    def __del__(self):
        """Clean up the temporary file ONLY if this artifact created it from scratch."""
        if getattr(self, 'is_owner', False):
            try:
                if os.path.exists(self.path):
                    os.remove(self.path)
            except OSError:
                pass

class MLIRModel(ConquerArtifact):
    def __init__(self, content: Union[str, bytes, None] = None, filepath: Optional[str] = None):
        super().__init__(content=content, filepath=filepath, suffix=".mlir")

class QuantisationPolicy(ConquerArtifact):
    def __init__(self, content: Union[str, bytes, None] = None, filepath: Optional[str] = None):
        super().__init__(content=content, filepath=filepath, suffix=".json")

    def as_dict(self) -> Dict:
        return json.loads(self.read())

class CompiledModule(ConquerArtifact):
    def __init__(self, content: Union[str, bytes, None] = None, filepath: Optional[str] = None):
        super().__init__(content=content, filepath=filepath, suffix=".bin")

class ConquerException(Exception):
    pass

class ConquerCLI:
    def __init__(self, executable_path: str = "conquer-opt"):
        self.exec_path = executable_path

    def _run_cmd(self, cmd: List[str], timeout: int = 15 * 60):
        try:
            return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
        except subprocess.CalledProcessError as e:
            error_msg = f"ConQuER CLI failed with exit code {e.returncode}\n"
            error_msg += f"Command: {' '.join(cmd)}\n"
            error_msg += f"Stderr:\n{e.stderr}"
            raise ConquerException(error_msg) from None

    def _resolve_artifact(self, item: Union[ConquerArtifact, str], artifact_class: type) -> ConquerArtifact:
        """Smart resolution: checks if string is a file path or raw content."""
        if isinstance(item, ConquerArtifact): return item
        if isinstance(item, str) and os.path.exists(item): return artifact_class(filepath=item)
        if isinstance(item, str): return artifact_class(content=item)
        raise ValueError(f"Expected Artifact or string, got {type(item)}")

    def _prepare_inputs(self, inputs: List[Union[str, np.ndarray]]) -> Tuple[str, List[str], List[str]]:
        """Handles a mix of file paths and numpy arrays."""
        input_dir = tempfile.mkdtemp(prefix="conquer_inputs_", dir=_get_dir())
        cleanup_paths = [input_dir]
        active_paths = []

        for i, item in enumerate(inputs):
            if isinstance(item, np.ndarray):
                path = os.path.join(input_dir, f"input_{i}.npy")
                np.save(path, item)
                active_paths.append(path)
            elif isinstance(item, str) and os.path.exists(item):
                dest_path = os.path.join(input_dir, f"input_{i}_{os.path.basename(item)}")
                shutil.copy2(item, dest_path)
                active_paths.append(dest_path)
            else:
                raise ValueError("Inputs must be np.ndarray or valid file paths.")
        return input_dir, active_paths, cleanup_paths

    def _cleanup_files(self, paths: List[str]):
        for p in paths:
            try:
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            except OSError:
                pass

    def _evaluate_via_adb(self, compiled_path: str, in_paths: List[str], target: str, timeout: int = 3 * 60) -> Tuple[float, List[List[float]]]:
        """Runs both benchmark and output extraction via ADB, minimizing file pushes."""
        pid = os.getpid()
        device_module = f"/data/local/tmp/model_{pid}.vmfb"
        self._run_cmd(["adb", "push", compiled_path, device_module], timeout=60)

        device_inputs = []
        for i, in_path in enumerate(in_paths):
            dev_path = f"/data/local/tmp/input_{i}_{pid}.npy"
            self._run_cmd(["adb", "push", in_path, dev_path], timeout=60)
            device_inputs.append(dev_path)

        driver = "vulkan" if "gpu" in target else "local-task"
        base_cmd = ["adb", "shell", "", f"--device={driver}", f"--module={device_module}", "--function=main"]
        for dev_path in device_inputs:
            base_cmd.append(f"--input=@{dev_path}")

        try:
            bench_cmd = base_cmd.copy()
            bench_cmd[2] = "/data/local/tmp/iree-benchmark-module"
            bench_cmd.append("--benchmark_format=json")
            bench_res = self._run_cmd(bench_cmd, timeout=timeout)
            json_str = bench_res.stdout[bench_res.stdout.find("{"):]

            latency = next(b["real_time"] / 1000.0 for b in json.loads(json_str).get("benchmarks", [])
                           if b.get("run_type") == "aggregate" and b.get("aggregate_name") == "median")

            run_cmd = base_cmd.copy()
            run_cmd[2] = "/data/local/tmp/iree-run-module"
            run_res = self._run_cmd(run_cmd, timeout=timeout)
            outputs = []
            for line in run_res.stdout.splitlines():
                if "=" in line and any(dtype in line for dtype in ["f32", "i8", "i32", "f16"]):
                    outputs.append([float(x) for x in line.split("=", 1)[1].strip().split()])

            return latency, outputs
        finally:
            self._run_cmd(["adb", "shell", "rm", "-f", device_module] + device_inputs, timeout=60)

    def evaluate_compiled_model(self, model: Union[MLIRModel, str], compiled_module: Union[CompiledModule, str],
                                inputs: List[Union[str, np.ndarray]], target: str = "cpu", timeout: int = 3 * 60) -> Tuple[float, List[List[float]]]:
        """Unified method to time the execution and extract the output simultaneously."""
        resolved_model = self._resolve_artifact(model, MLIRModel)
        resolved_compiled = self._resolve_artifact(compiled_module, CompiledModule)
        in_dir, in_paths, cleanup_in = self._prepare_inputs(inputs)

        try:
            if "adb" in target:
                return self._evaluate_via_adb(resolved_compiled.path, in_paths, target)

            cmd = [
                self.exec_path, "run-precompiled",
                "-m", resolved_model.path,
                "-c", resolved_compiled.path,
                "-t", target,
                "-i", in_dir
            ]

            start_time = time.time()
            result = self._run_cmd(cmd, timeout=timeout)
            latency = time.time() - start_time

            outputs = []
            for line in result.stdout.splitlines():
                if line.startswith("Output:"):
                    parts = line.replace("Output:", "").strip().split()
                    outputs.append([float(x) for x in parts])

            return latency, outputs
        finally:
            self._cleanup_files(cleanup_in)

    def generate_policy(self, model: Union[MLIRModel, str], timeout: int = 30) -> QuantisationPolicy:
        resolved_model = self._resolve_artifact(model, MLIRModel)
        output_policy = QuantisationPolicy()
        self._run_cmd([self.exec_path, "generate-policy", "-m", resolved_model.path, "-o", output_policy.path], timeout=timeout)
        return output_policy

    def apply_policy(self, model: Union[MLIRModel, str], policy: Union[QuantisationPolicy, str], calibration_inputs: List[Union[str, np.ndarray]], timeout: int = 30) -> MLIRModel:
        resolved_model = self._resolve_artifact(model, MLIRModel)
        resolved_policy = self._resolve_artifact(policy, QuantisationPolicy)
        calib_dir, calib_paths, cleanup_calib = self._prepare_inputs(calibration_inputs)
        output_model = MLIRModel()

        try:
            self._run_cmd([self.exec_path, "apply-policy", "-m", resolved_model.path, "-c", resolved_policy.path, "--calibration-inputs", calib_dir, "-o", output_model.path], timeout=timeout)
            return output_model
        finally:
            self._cleanup_files(cleanup_calib)

    def run_model(self, model: Union[MLIRModel, str], inputs: List[Union[str, np.ndarray]], target: str = "cpu", policy: Optional[Union[QuantisationPolicy, str]] = None, calibration_inputs: Optional[List[Union[str, np.ndarray]]] = None, timeout: int = 3 * 60) -> List[List[float]]:
        resolved_model = self._resolve_artifact(model, MLIRModel)
        in_dir, in_paths, cleanup_in = self._prepare_inputs(inputs)
        calib_dir, calib_paths, cleanup_calib = self._prepare_inputs(calibration_inputs) if calibration_inputs else ("", [], [])

        try:
            cmd = [self.exec_path, "run", "-m", resolved_model.path, "-t", target, "-i", in_dir]
            if policy: cmd.extend(["-c", self._resolve_artifact(policy, QuantisationPolicy).path])
            if calib_paths: cmd.extend(["--calibration-inputs", calib_dir])

            result = self._run_cmd(cmd, timeout=timeout)
            return [[float(x) for x in line.replace("Output:", "").strip().split()] for line in result.stdout.splitlines() if line.startswith("Output:")]
        finally:
            self._cleanup_files(cleanup_in + cleanup_calib)

    def compile_model(self, model: Union[MLIRModel, str], target: str = "cpu", policy: Optional[Union[QuantisationPolicy, str]] = None, calibration_inputs: Optional[List[Union[str, np.ndarray]]] = None, timeout: int = 10 * 60) -> CompiledModule:
        resolved_model = self._resolve_artifact(model, MLIRModel)
        output_compiled = CompiledModule()
        cmd = [self.exec_path, "compile", "-m", resolved_model.path, "-t", target, "-o", output_compiled.path]
        calib_dir, calib_paths, cleanup_calib = ("", [], [])

        if policy: cmd.extend(["-c", self._resolve_artifact(policy, QuantisationPolicy).path])
        if calibration_inputs:
            calib_dir, calib_paths, cleanup_calib = self._prepare_inputs(calibration_inputs)
            cmd.extend(["--calibration-inputs", calib_dir])

        try:
            self._run_cmd(cmd, timeout=timeout)
            return output_compiled
        finally:
            self._cleanup_files(cleanup_calib)

    def mutate_layer(self, layer_name: str, allowed_precisions: Optional[List[str]] = None, allowed_calibrations: Optional[List[str]] = None, timeout: int = 60) -> ConquerArtifact:
        if allowed_calibrations is None:
            # minmax, percentile, or entropy as that is written
            allowed_calibrations = ["entropy"]
        output_mutants = ConquerArtifact(suffix=".json")
        cmd = [self.exec_path, "mutate-layer", "-l", layer_name, "-o", output_mutants.path]
        if allowed_precisions: cmd.extend(["-p", ",".join(allowed_precisions)])
        if allowed_calibrations: cmd.extend(["-c", ",".join(allowed_calibrations)])
        self._run_cmd(cmd, timeout=timeout)
        return output_mutants

    def extract_dag(self, model: Union[MLIRModel, str], timeout: int = 60) -> ConquerArtifact:
        resolved_model = self._resolve_artifact(model, MLIRModel)
        output_dag = ConquerArtifact(suffix=".json")
        self._run_cmd([self.exec_path, "extract-dag", "-m", resolved_model.path, "-o", output_dag.path], timeout=timeout)
        return output_dag

    def benchmark_compiled_model(
            self,
            model: Union[MLIRModel, str],
            compiled_module: Union[CompiledModule, str],
            inputs: List[Union[str, np.ndarray]],
            target: str = "cpu",
            warmup: int = 3,
            iterations: int = 7,
            timeout: int = 15 * 60,
    ) -> Dict[str, Any]:
        """
        Benchmark a precompiled module using ConQuER's benchmark-precompiled subcommand.

        Returns a dict like:
        {
          "warmup": 20,
          "iterations": 100,
          "invocations_per_iteration": 1,
          "min_ns": ...,
          "max_ns": ...,
          "mean_ns": ...,
          "median_ns": ...,
          "p95_ns": ...
        }

        Note:
          This path currently assumes benchmark models use a single runtime input.
          For benchmarking synthetic microbenchmarks, prefer constants for other operands.
        """
        resolved_model = self._resolve_artifact(model, MLIRModel)
        resolved_compiled = self._resolve_artifact(compiled_module, CompiledModule)
        single_input = [inputs[0]] if inputs else []
        in_dir, _, cleanup_in = self._prepare_inputs(single_input)
        output_json = ConquerArtifact(suffix=".json")

        try:
            cmd = [
                self.exec_path, "benchmark-precompiled",
                "-m", resolved_model.path,
                "-c", resolved_compiled.path,
                "-t", target,
                "-i", in_dir,
                "--warmup", str(warmup),
                "--iterations", str(iterations),
                "--json-out", output_json.path,
            ]
            self._run_cmd(cmd, timeout=timeout)
            return json.loads(output_json.read())
        finally:
            self._cleanup_files(cleanup_in)
