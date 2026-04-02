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

import logging
from pathlib import Path

from triton_kernel_agent.platform.registry import registry


def test_xpu_registry_has_all_components():
    components = [
        "verifier",
        "benchmarker",
        "worker_runner",
        "specs_provider",
        "profiler",
        "roofline_analyzer",
        "bottleneck_analyzer",
        "rag_prescriber",
    ]
    for component in components:
        assert registry.has(component, "xpu"), f"missing xpu {component}"


def test_xpu_registry_can_create_all_components(tmp_path: Path):
    config = {
        "verifier": "xpu",
        "benchmarker": "xpu",
        "worker_runner": "xpu",
        "specs_provider": "xpu",
        "profiler": "xpu",
        "roofline_analyzer": "xpu",
        "bottleneck_analyzer": "xpu",
        "rag_prescriber": "xpu",
    }

    components = registry.create_from_config(
        config,
        log_dir=tmp_path,
        logger=logging.getLogger("test_xpu_registry"),
        artifacts_dir=tmp_path / "artifacts",
        benchmark_lock=object(),
        profiling_semaphore=object(),
        openai_model="gpt-5",
        high_reasoning_effort=True,
        bottleneck_override=None,
        worker_kwargs={},
    )

    assert set(components) == set(config)
    assert components["verifier"].__class__.__name__ == "XpuVerifier"
    assert components["benchmarker"].__class__.__name__ == "XpuBenchmarker"
    assert components["worker_runner"].__class__.__name__ == "XpuWorkerRunner"
