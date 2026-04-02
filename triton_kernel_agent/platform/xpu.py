# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Intel XPU implementations of platform interfaces.

Stage-1 implementation goals:
- Provide a first-class ``xpu`` backend in the platform registry.
- Keep optimisation pipeline runnable in environments without VTune.
- Expose stable profiler/analysis interfaces so VTune integration can be
  implemented incrementally in stage-2.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import BottleneckResult
from triton_kernel_agent.platform.interfaces import (
    AcceleratorSpecsProvider,
    BottleneckAnalyzerBase,
    KernelBenchmarker,
    KernelProfilerBase,
    KernelVerifier,
    RAGPrescriberBase,
    RooflineAnalyzerBase,
    RooflineResult,
    WorkerRunner,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Manager-level XPU components
# ---------------------------------------------------------------------------


class XpuVerifier(KernelVerifier):
    """Verifies kernels using ``VerificationWorker`` on XPU target platform."""

    def __init__(self, log_dir: Path, logger: logging.Logger) -> None:
        self.log_dir = log_dir
        self.logger = logger

    def verify(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: list[str],
    ) -> bool:
        from triton_kernel_agent.worker import VerificationWorker

        verify_dir = self.log_dir / "initial_verify"
        verify_dir.mkdir(parents=True, exist_ok=True)

        worker = VerificationWorker(
            worker_id=-1,
            workdir=verify_dir,
            log_dir=verify_dir,
            target_platform="xpu",
        )

        success, _, error = worker.verify_with_refinement(
            kernel_code=kernel_code,
            test_code=test_code,
            problem_description=problem_file.read_text(),
            max_refine_attempts=0,
        )

        if not success:
            self.logger.error(
                f"Initial kernel failed XPU correctness verification: {error[:200]}"
            )
        else:
            self.logger.info("Initial kernel passed XPU correctness verification")

        return success


class XpuBenchmarker(KernelBenchmarker):
    """Benchmarks kernels and baselines on XPU via Benchmark component."""

    def __init__(
        self,
        log_dir: Path,
        logger: logging.Logger,
        benchmark_lock: Any,
        warmup: int = 25,
        repeat: int = 100,
    ) -> None:
        self.log_dir = log_dir
        self.logger = logger
        self.benchmark_lock = benchmark_lock
        self.warmup = warmup
        self.repeat = repeat

    def _get_benchmarker(self):
        from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import (
            Benchmark,
        )

        artifacts_dir = self.log_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return Benchmark(
            logger=self.logger,
            artifacts_dir=artifacts_dir,
            benchmark_lock=self.benchmark_lock,
            worker_id=-1,
            warmup=self.warmup,
            repeat=self.repeat,
            target_platform="xpu",
        )

    def benchmark_kernel(self, kernel_code: str, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        artifacts_dir = self.log_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        kernel_file = artifacts_dir / "initial_kernel.py"
        kernel_file.write_text(kernel_code, encoding="utf-8")

        result = benchmarker.benchmark_kernel(kernel_file, problem_file)
        kernel_time = result.get("time_ms", float("inf"))

        if kernel_time != float("inf"):
            self.logger.info(f"Initial XPU kernel time: {kernel_time:.4f}ms")

        return kernel_time

    def benchmark_reference(self, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        result = benchmarker.benchmark_pytorch(problem_file)
        pytorch_time = result.get("time_ms", float("inf"))

        if pytorch_time != float("inf"):
            self.logger.info(f"XPU PyTorch baseline: {pytorch_time:.4f}ms")

        return pytorch_time

    def benchmark_reference_compiled(self, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        result = benchmarker.benchmark_pytorch_compile(problem_file)
        compile_time = result.get("time_ms", float("inf"))

        if compile_time != float("inf"):
            self.logger.info(f"XPU PyTorch compile baseline: {compile_time:.4f}ms")

        return compile_time


class XpuWorkerRunner(WorkerRunner):
    """Spawns ``OptimizationWorker`` processes for XPU target platform.

    Stage-1 uses placeholder profiling/benchmark components but runs the
    real optimize/verify loop, so the flow is executable end-to-end.
    """

    def __init__(
        self,
        log_dir: Path,
        logger: logging.Logger,
        benchmark_lock: Any,
        profiling_semaphore: Any,
        openai_model: str,
        high_reasoning_effort: bool,
        bottleneck_override: str | None,
        worker_kwargs: dict[str, Any],
    ) -> None:
        self.log_dir = log_dir
        self.logger = logger
        self.benchmark_lock = benchmark_lock
        self.profiling_semaphore = profiling_semaphore
        self.openai_model = openai_model
        self.high_reasoning_effort = high_reasoning_effort
        self.bottleneck_override = bottleneck_override
        self.worker_kwargs = worker_kwargs

    def run_workers(
        self,
        candidates: list[dict[str, Any]],
        round_num: int,
        problem_file: Path,
        test_code: list[str],
        pytorch_baseline: float,
        shared_history: list[dict],
        shared_reflexions: list[dict],
    ) -> list[dict[str, Any]]:
        result_queue = mp.Queue()
        workers = []

        for i, candidate in enumerate(candidates):
            workdir = self.log_dir / "workers" / f"w{i}" / f"r{round_num}"
            workdir.mkdir(parents=True, exist_ok=True)

            args = (
                i,
                candidate["parent"].kernel_code,
                candidate["parent"].metrics.time_ms,
                candidate["parent"].program_id,
                problem_file,
                test_code,
                workdir,
                workdir / "logs",
                result_queue,
                self.benchmark_lock,
                self.profiling_semaphore,
                pytorch_baseline,
                candidate["bottleneck_id"],
                self.openai_model,
                self.high_reasoning_effort,
                self.bottleneck_override,
                self.worker_kwargs,
                shared_history,
                shared_reflexions,
            )
            p = mp.Process(target=_xpu_worker_process, args=args)
            p.start()
            workers.append(p)

        worker_timeout = 1800
        deadline = time.time() + worker_timeout
        for w in workers:
            remaining = max(0, deadline - time.time())
            w.join(timeout=remaining)
            if w.is_alive():
                self.logger.warning(f"[xpu] Worker {w.pid} timed out, terminating")
                w.terminate()
                w.join(timeout=5)
                if w.is_alive():
                    self.logger.warning(f"[xpu] Worker {w.pid} still alive, killing")
                    w.kill()
                    w.join(timeout=2)
            w.close()

        results: list[dict[str, Any]] = []
        while not result_queue.empty():
            try:
                results.append(result_queue.get_nowait())
            except Exception:
                break

        result_queue.close()
        result_queue.join_thread()

        successful = sum(1 for r in results if r.get("success"))
        self.logger.info(
            f"[xpu] Round {round_num}: {successful}/{len(candidates)} workers succeeded "
            f"({len(results)} results received)"
        )

        return results


def _xpu_worker_process(
    worker_id: int,
    kernel_code: str,
    known_time: float,
    parent_id: str,
    problem_file: Path,
    test_code: list[str],
    workdir: Path,
    log_dir: Path,
    result_queue: mp.Queue,
    benchmark_lock: Any,
    profiling_semaphore: Any,
    pytorch_baseline: float,
    bottleneck_id: int,
    openai_model: str,
    high_reasoning_effort: bool,
    bottleneck_override: str | None,
    worker_kwargs: dict,
    prior_history: list[dict],
    prior_reflexions: list[dict],
) -> None:
    """Worker process function for Intel XPU optimization."""
    import sys

    kernel_agent_path = Path(__file__).parent.parent.parent
    if str(kernel_agent_path) not in sys.path:
        sys.path.insert(0, str(kernel_agent_path))

    try:
        from triton_kernel_agent.opt_worker import OptimizationWorker

        workdir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(problem_file, workdir / "problem.py")

        merged_worker_kwargs = dict(worker_kwargs)
        merged_worker_kwargs.setdefault("target_platform", "xpu")

        worker = OptimizationWorker(
            worker_id=worker_id,
            workdir=workdir,
            log_dir=log_dir,
            openai_model=openai_model,
            high_reasoning_effort=high_reasoning_effort,
            bottleneck_id=bottleneck_id,
            benchmark_lock=benchmark_lock,
            profiling_semaphore=profiling_semaphore,
            pytorch_baseline_time=pytorch_baseline,
            bottleneck_override=bottleneck_override,
            prior_history=prior_history,
            prior_reflexions=prior_reflexions,
            **merged_worker_kwargs,
        )

        success, best_kernel, metrics = worker.optimize_kernel(
            kernel_code=kernel_code,
            problem_file=problem_file,
            test_code=test_code,
            known_kernel_time=known_time,
            max_opt_rounds=1,
        )

        result_queue.put(
            {
                "success": success,
                "worker_id": worker_id,
                "kernel_code": best_kernel,
                "time_ms": metrics.get("best_time_ms", float("inf")),
                "parent_id": parent_id,
                "attempt": metrics.get("last_attempt"),
                "reflexion": metrics.get("last_reflexion"),
            }
        )
    except Exception as e:
        result_queue.put(
            {
                "success": False,
                "worker_id": worker_id,
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
        )


# ---------------------------------------------------------------------------
# Worker-level XPU components
# ---------------------------------------------------------------------------


class XpuAcceleratorSpecsProvider(AcceleratorSpecsProvider):
    """Returns minimal Intel XPU specs for prompt/analysis compatibility."""

    def get_specs(self, device_name: str | None = None) -> dict[str, Any]:
        return {
            "name": device_name or "Intel XPU",
            "architecture": "xpu",
            "peak_fp32_tflops": 0.0,
            "peak_memory_bw_gbps": 0.0,
            "sm_count": 0,
        }


class XpuKernelProfiler(KernelProfilerBase):
    """VTune profiler placeholder for stage-1.

    Stage-2 will execute VTune CLI and map metrics into the expected schema.
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        vtune_bin_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._logger = logger or logging.getLogger(__name__)
        self._log_dir = log_dir
        self._vtune_bin_path = vtune_bin_path

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = 2,
    ) -> Any | None:
        self._logger.info(
            "[xpu] VTune interface placeholder in use (round %d, kernel=%s)",
            round_num,
            kernel_file,
        )
        # Minimal schema compatible with orchestrator's expected structure:
        # {kernel_name: {metric_name: value}}
        metrics = {
            "xpu_kernel": {
                "xpu.compute_throughput_pct": 0.0,
                "xpu.memory_throughput_pct": 0.0,
                "xpu.occupancy_pct": 0.0,
            }
        }

        class _XpuProfilerResults:
            def __init__(self, data: dict[str, Any]) -> None:
                self.metrics = data

        return _XpuProfilerResults(metrics)


class XpuRooflineAnalyzer(RooflineAnalyzerBase):
    """Placeholder roofline analyzer for XPU stage-1."""

    def analyze(self, ncu_metrics: dict[str, Any]) -> RooflineResult:
        return RooflineResult(
            bottleneck="xpu-analysis-pending",
            warnings=["XPU roofline analysis is not implemented yet."],
        )

    def should_stop(self, result: RooflineResult) -> tuple[bool, str]:
        return True, "xpu roofline placeholder — stop"

    def reset_history(self) -> None:
        pass


class XpuBottleneckAnalyzer(BottleneckAnalyzerBase):
    """Placeholder bottleneck analyzer for XPU stage-1."""

    def __init__(self, **kwargs: Any) -> None:
        self.roofline = XpuRooflineAnalyzer()

    def analyze(
        self,
        kernel_code: str,
        ncu_metrics: dict[str, Any],
        round_num: int = 0,
        roofline_result: RooflineResult | None = None,
    ) -> list[Any]:
        logger.info("[xpu] Returning placeholder bottleneck diagnosis")
        return [
            BottleneckResult(
                category="compute",
                summary="XPU placeholder diagnosis: start from compute-side tuning.",
                reasoning=(
                    "VTune metrics integration is pending; this fallback keeps the "
                    "optimize/verify loop active for stage-1 integration."
                ),
                root_causes=[
                    {
                        "cause": "Kernel launch/config likely not tuned for XPU execution units",
                        "details": "Placeholder root cause until VTune evidence is wired",
                    }
                ],
                recommended_fixes=[
                    {
                        "fix": "Adjust tile sizes / num_warps / num_stages conservatively",
                        "priority": "high",
                    }
                ],
            )
        ]


class XpuRAGPrescriber(RAGPrescriberBase):
    """Placeholder RAG prescriber for XPU stage-1."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    def retrieve(self, query: str) -> tuple[Any | None, Any]:
        return None, []

    def build_context(self, opt_node: Any, **kwargs: Any) -> str:
        return ""
