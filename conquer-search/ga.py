import argparse
import glob
import json
import os
import random
import threading
import time
import traceback
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union, Tuple

import dill as pickle
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.termination import Termination
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from conquer import ConquerCLI, MLIRModel, QuantisationPolicy
from cost_model import CostModelConfig, SurrogateCostModel
from accuracy_cost_model import AccuracyModelConfig, SurrogateAccuracyModel
from hardware_profile import HardwareProfile
from model_proxy import QuantizedDAG


HW_EXECUTION_LOCK = threading.Lock()


def lerp(a: float, b: float, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return (1.0 - t) * a + t * b


def cosine_distance(pred: List[float], ref: List[float]) -> float:
    p = np.asarray(pred, dtype=float)
    r = np.asarray(ref, dtype=float)
    p_norm = np.linalg.norm(p)
    r_norm = np.linalg.norm(r)
    if p_norm == 0.0 or r_norm == 0.0:
        return 1.0
    cos_sim = np.dot(p, r) / (p_norm * r_norm)
    cos_sim = max(min(float(cos_sim), 1.0), -1.0)
    return 1.0 - cos_sim


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(values), endpoint=True)
    return ranks


def weighted_sample_without_replacement(indices: List[int], weights: np.ndarray, k: int) -> List[int]:
    if k <= 0 or len(indices) == 0:
        return []
    if k >= len(indices):
        return list(indices)

    w = np.asarray(weights, dtype=float)
    w = np.maximum(w, 1e-12)
    total = float(w.sum())
    if total <= 0.0 or not np.isfinite(total):
        w = np.ones(len(indices), dtype=float) / len(indices)
    else:
        w = w / total

    selected = np.random.choice(len(indices), size=k, replace=False, p=w)
    return [indices[i] for i in selected]


@dataclass
class GAConfig:
    random_seed: int = 1

    population_size: int = 48
    n_offsprings: int = 96
    generations: int = 200

    timeout_per_eval_s: float = 60.0
    timeout_ga_s: float = 21600.0
    max_concurrent_evals: int = 6
    concurrent_hw_eval: bool = False

    output_dir: str = "ga_output"
    resume: bool = False

    hil_interval: int = 1

    guidance_heuristics: List[str] = field(default_factory=lambda: ["prefer-float-activations"])
    top_n: int = 1
    max_error_constraint: float = 0.5

    stagnation_limit: int = 12
    termination_mode: str = "either"
    ideal_atol: List[float] = field(default_factory=lambda: [5e-5, 1e-6])
    ideal_rtol: List[float] = field(default_factory=lambda: [1e-2, 5e-2])
    hv_atol: float = 1e-4
    hv_rtol: float = 1e-3
    hv_ref_point: List[float] = field(default_factory=lambda: [1.1, 1.1])
    hv_norm_ideal: Optional[List[float]] = None
    hv_norm_nadir: Optional[List[float]] = None

    enable_memory_latency: bool = True
    enable_compute_latency: bool = True
    enable_dispatch_overhead: bool = True
    enable_cast_penalties: bool = True
    enable_empirical_overrides: bool = True
    enable_support_penalties: bool = True
    enable_hw_proxy: bool = True
    enable_acc_proxy: bool = True

    mutation_frac_start: float = 0.20
    mutation_frac_end: float = 0.05
    exploration_frac_start: float = 0.20
    exploration_frac_end: float = 0.05
    
    latency_exploit_start: float = 0.50
    latency_exploit_end: float = 0.75
    accuracy_exploit_start: float = 0.50
    accuracy_exploit_end: float = 0.75

    min_explore: int = 2
    selection_jitter_start: float = 0.20
    selection_jitter_end: float = 0.02

    proxy_learning_window: int = 256
    proxy_min_samples: int = 8
    proxy_ridge: float = 1e-6


class OnlineLogCalibrator:
    def __init__(self, window: int = 256, min_samples: int = 8, ridge: float = 1e-6):
        self.window = window
        self.min_samples = min_samples
        self.ridge = ridge
        self.xs = deque(maxlen=window)
        self.ys = deque(maxlen=window)
        self.a = 1.0
        self.b = 0.0
        self.resid_std = 0.75

    def update(self, proxy_value: float, actual_value: float):
        px = max(float(proxy_value), 1e-12)
        ay = max(float(actual_value), 1e-12)
        self.xs.append(px)
        self.ys.append(ay)
        self._fit()

    def _fit(self):
        if len(self.xs) < 2:
            self.a = 1.0
            self.b = 0.0
            self.resid_std = 0.75
            return

        x = np.log(np.asarray(self.xs, dtype=float))
        y = np.log(np.asarray(self.ys, dtype=float))

        A = np.stack([x, np.ones_like(x)], axis=1)
        ATA = A.T @ A + self.ridge * np.eye(2)
        ATy = A.T @ y
        coef = np.linalg.solve(ATA, ATy)

        self.a = float(np.clip(coef[0], 0.25, 4.0))
        self.b = float(np.clip(coef[1], -8.0, 8.0))

        pred = self.a * x + self.b
        resid = y - pred
        self.resid_std = float(max(np.sqrt(np.mean(resid ** 2)), 0.10))

    def predict_with_uncertainty(self, proxy_value: float) -> Tuple[float, float]:
        x = max(float(proxy_value), 1e-12)

        if len(self.xs) < self.min_samples:
            mean = x
            unc = max(0.75 * x, 1e-12)
            return mean, unc

        mean = float(np.exp(self.a * np.log(x) + self.b))
        rel = max(np.exp(self.resid_std) - 1.0, 0.10)
        unc = max(mean * rel, 1e-12)
        return mean, unc


@dataclass
class ProxyCandidate:
    idx: int
    layers_dict: Dict[str, Any]
    policy_json: str

    trace: Dict[str, Any] = field(default_factory=dict)

    artifact: Any = None
    compiled_artifact: Any = None

    failed: bool = False
    model_size_mb: float = 1.0e9

    raw_latency_ns: float = 1.0e12
    raw_acc_pen: float = 1.0e12

    pred_latency_s: float = 1.0e9
    pred_error: float = 1.0
    latency_unc_s: float = 1.0
    error_unc: float = 1.0
    novelty: float = 0.0


class ConquerProblem(Problem):
    def __init__(
            self,
            cli: ConquerCLI,
            base_policy_dict: Dict[str, Any],
            model: Union[str, MLIRModel],
            inputs: List[np.ndarray],
            calib_inputs: List[np.ndarray],
            target_hardware: str,
            hardware_profile: HardwareProfile,
            config: GAConfig,
    ):
        super().__init__(n_var=1, n_obj=2, n_constr=1)

        self.cli = cli
        self.base_policy = base_policy_dict
        self.base_layers = base_policy_dict.get("layers", {})
        self.model = model
        self.inputs = inputs
        self.calib_inputs = calib_inputs
        self.target_hardware = target_hardware
        self.hw_profile = hardware_profile
        self.config = config
        self.size_cache: Dict[str, float] = {}
        self.exact_evaluation_cache: Dict[str, List[float]] = {}
        self.exact_success_archive: Dict[str, Dict[str, Any]] = {}

        self.hw_surrogate = SurrogateCostModel(
            CostModelConfig(
                enable_memory_latency=config.enable_memory_latency,
                enable_compute_latency=config.enable_compute_latency,
                enable_dispatch_overhead=config.enable_dispatch_overhead,
                enable_cast_penalties=config.enable_cast_penalties,
                enable_empirical_overrides=config.enable_empirical_overrides,
                enable_support_penalties=config.enable_support_penalties,
            )
        )
        self.acc_surrogate = SurrogateAccuracyModel(AccuracyModelConfig())

        self.latency_cal = OnlineLogCalibrator(
            window=config.proxy_learning_window,
            min_samples=config.proxy_min_samples,
            ridge=config.proxy_ridge,
        )
        self.error_cal = OnlineLogCalibrator(
            window=config.proxy_learning_window,
            min_samples=config.proxy_min_samples,
            ridge=config.proxy_ridge,
        )

        self.eval_round = 0
        self.nds = NonDominatedSorting()

        self.cache_lock = threading.Lock()
        self.log_lock = threading.Lock()

        os.makedirs(config.output_dir, exist_ok=True)
        self.log_file = os.path.join(config.output_dir, "evaluation_trace.jsonl")
        if not config.resume:
            with open(self.log_file, "w") as f:
                pass

        if config.hil_interval == 0:
            print("[*] HIL disabled (hil_interval=0). Skipping baseline hardware benchmark.")
            self.reference_outputs = []
            self.baseline_latency_s = 1.0
            return

        print("[*] Generating baseline outputs...")
        self.reference_outputs = self.cli.run_model(self.model, self.inputs, self.target_hardware, timeout = 10 * 60) # 10 minute timeout as we compile and build, for VIT this takes a while.

        print("[*] Benchmarking original baseline model latency...")
        try:
            # 1. Compile the original unquantized model with no policy applied
            base_compiled = self.cli.compile_model(self.model, target=self.target_hardware)

            # 2. Profile it on the hardware using your newly patched fast function
            base_bench = self.cli.benchmark_compiled_model(
                model=self.model,
                compiled_module=base_compiled,
                inputs=self.inputs,
                target=self.target_hardware,
                warmup=3,
                iterations=10
            )
            self.baseline_latency_s = base_bench.get("median_ns", 1.0e18) / 1.0e9
            print(f"[*] Baseline Model Latency: {self.baseline_latency_s:.6f}s")

            # Save this baseline info into a separate json file in your output directory
            with open(os.path.join(config.output_dir, "baseline_hardware_stats.json"), "w") as f:
                json.dump({"baseline_latency_s": self.baseline_latency_s}, f, indent=2)

        except Exception as e:
            print(f"[Warning] Failed to benchmark baseline model: {e}. Defaulting baseline tracking to 1.0s")
            self.baseline_latency_s = 1.0

    def __getstate__(self):
        state = self.__dict__.copy()
        for k in ["cache_lock", "log_lock", "inputs", "calib_inputs", "reference_outputs", "model"]:
            state.pop(k, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache_lock = threading.Lock()
        self.log_lock = threading.Lock()

    def export_state(self) -> Dict[str, Any]:
        return {
            "size_cache": self.size_cache,
            "exact_evaluation_cache": self.exact_evaluation_cache,
            "exact_success_archive": self.exact_success_archive,
            "latency_cal": self.latency_cal,
            "error_cal": self.error_cal,
            "eval_round": self.eval_round,
        }

    def import_state(self, state: Dict[str, Any]):
        self.size_cache = state.get("size_cache", {})
        self.exact_evaluation_cache = state.get("exact_evaluation_cache", {})
        self.exact_success_archive = state.get("exact_success_archive", {})
        self.latency_cal = state.get("latency_cal", self.latency_cal)
        self.error_cal = state.get("error_cal", self.error_cal)
        self.eval_round = state.get("eval_round", self.eval_round)

    def _write_trace(self, trace: Dict[str, Any], res: List[float]):
        record = dict(trace)
        record["latency_s"] = res[0]
        record["error"] = res[1]
        record["model_size_mb"] = trace.get("model_size_mb", None)
        record["end_time"] = time.time()
        record["duration_s"] = record["end_time"] - record.get("start_time", record["end_time"])
        with self.log_lock:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(record) + "\n")

    def _measure_error(self, outputs: List[List[float]]) -> float:
        total_error = 0.0

        for i, out in enumerate(outputs):
            ref = self.reference_outputs[i]
            out_np = np.asarray(out, dtype=float)

            # --- ADD THIS CHECK ---
            # If the model produced NaN or Infinity, it's garbage. Give it max error.
            if not np.all(np.isfinite(out_np)):
                total_error += 1.0
                continue

            if self.config.top_n == 1:
                total_error += 0.0 if np.argmax(out_np) == np.argmax(ref) else 1.0
            elif self.config.top_n > 1:
                ref_np = np.asarray(ref)
                n_limit = min(self.config.top_n, len(ref_np))
                ref_top_n = np.argsort(ref_np)[-n_limit:]
                class_err = 0.0 if int(np.argmax(out_np)) in ref_top_n else 1.0

                dist_err = cosine_distance(out, ref)
                if np.isnan(dist_err):  # Extra safety net
                    dist_err = 1.0

                total_error += class_err + (0.1 * dist_err)
            else:
                dist_err = cosine_distance(out, ref)
                total_error += 1.0 if np.isnan(dist_err) else dist_err

        return total_error / len(outputs) if outputs else 1.0

    def _novelty(self, layers_dict: Dict[str, Any]) -> float:
        if not self.base_layers:
            return 0.0
        changed = 0
        for k, v in layers_dict.items():
            if self.base_layers.get(k) != v:
                changed += 1
        return changed / max(len(self.base_layers), 1)

    def get_exact_archive_F(self) -> Optional[np.ndarray]:
        if not self.exact_success_archive:
            return None

        keys = list(self.exact_success_archive.keys())
        F = np.asarray([self.exact_success_archive[k]["F"] for k in keys], dtype=float)
        if F.ndim != 2 or len(F) == 0:
            return None

        mask = np.all(np.isfinite(F), axis=1)
        F = F[mask]
        return F if len(F) > 0 else None

    def get_exact_front_records(self) -> List[Dict[str, Any]]:
        if not self.exact_success_archive:
            return []

        keys = list(self.exact_success_archive.keys())
        F = np.asarray([self.exact_success_archive[k]["F"] for k in keys], dtype=float)
        if F.ndim != 2 or len(F) == 0:
            return []

        mask = np.all(np.isfinite(F), axis=1)
        keys = [k for k, m in zip(keys, mask) if m]
        F = F[mask]

        if len(F) == 0:
            return []

        nd_idx = self.nds.do(F, only_non_dominated_front=True)
        records = [self.exact_success_archive[keys[i]] for i in nd_idx]
        records.sort(key=lambda r: (r["F"][0], r["F"][1]))
        return records

    def get_exact_front_F(self) -> Optional[np.ndarray]:
        records = self.get_exact_front_records()
        if not records:
            return None
        F = np.asarray([r["F"] for r in records], dtype=float)
        return F if len(F) > 0 else None

    def _populate_proxy_predictions(self, candidates: List[ProxyCandidate]):
        for c in candidates:
            raw_lat_s = max(c.raw_latency_ns * 1e-9, 1e-12)
            c.pred_latency_s, c.latency_unc_s = self.latency_cal.predict_with_uncertainty(raw_lat_s)
            c.pred_error, c.error_unc = self.error_cal.predict_with_uncertainty(max(c.raw_acc_pen, 1e-12))

            c.trace["pred_latency_s"] = c.pred_latency_s
            c.trace["pred_error"] = c.pred_error
            c.trace["latency_unc_s"] = c.latency_unc_s
            c.trace["error_unc"] = c.error_unc
            c.trace["novelty"] = c.novelty

    def _random_select_for_full_eval(
            self,
            candidates: List[ProxyCandidate],
            budget: int,
    ) -> Tuple[List[ProxyCandidate], List[ProxyCandidate]]:
        chosen = set(random.sample(range(len(candidates)), min(budget, len(candidates))))

        selected = []
        rejected = []

        for i, c in enumerate(candidates):
            if i in chosen:
                c.trace["selection"] = "random_select"
                selected.append(c)
            else:
                c.trace["selection"] = "proxy_prune"
                rejected.append(c)

        return selected, rejected

    def _latency_only_select_for_full_eval(
            self,
            candidates: List[ProxyCandidate],
            budget: int,
    ) -> Tuple[List[ProxyCandidate], List[ProxyCandidate]]:
        progress = min(1.0, self.eval_round / max(self.config.generations, 1))

        F = np.asarray([[c.pred_latency_s, c.pred_error] for c in candidates], dtype=float)
        lat_rank = percentile_ranks(F[:, 0])

        lat_unc = np.asarray([c.latency_unc_s for c in candidates], dtype=float)
        novelty = np.asarray([c.novelty for c in candidates], dtype=float)

        lat_unc_rank = percentile_ranks(lat_unc)
        nov_rank = percentile_ranks(novelty)

        exploit_frac = lerp(self.config.latency_exploit_start, self.config.latency_exploit_end, progress)
        n_exploit = min(len(candidates), int(round(budget * exploit_frac)))
        n_remaining = budget - n_exploit

        ordered = list(np.argsort(lat_rank))
        chosen = ordered[:n_exploit]

        remaining_ids = [i for i in ordered[n_exploit:]]
        if n_remaining > 0 and remaining_ids:
            weights = 0.75 * lat_unc_rank[remaining_ids] + 0.25 * nov_rank[remaining_ids] + 1e-6
            chosen += weighted_sample_without_replacement(remaining_ids, weights, min(n_remaining, len(remaining_ids)))

        if len(chosen) < budget:
            leftovers = [i for i in range(len(candidates)) if i not in chosen]
            chosen += leftovers[:budget - len(chosen)]

        chosen = set(chosen)

        selected = []
        rejected = []

        for i, c in enumerate(candidates):
            if i in chosen:
                c.trace["selection"] = "latency_only_select"
                selected.append(c)
            else:
                c.trace["selection"] = "proxy_prune"
                rejected.append(c)

        return selected, rejected

    def _accuracy_only_select_for_full_eval(
            self,
            candidates: List[ProxyCandidate],
            budget: int,
    ) -> Tuple[List[ProxyCandidate], List[ProxyCandidate]]:
        progress = min(1.0, self.eval_round / max(self.config.generations, 1))
        threshold = self.config.max_error_constraint
        margin = lerp(0.08, 0.02, progress)

        F = np.asarray([[c.pred_latency_s, c.pred_error] for c in candidates], dtype=float)
        err_rank = percentile_ranks(F[:, 1])

        err_unc = np.asarray([c.error_unc for c in candidates], dtype=float)
        novelty = np.asarray([c.novelty for c in candidates], dtype=float)

        err_unc_rank = percentile_ranks(err_unc)
        nov_rank = percentile_ranks(novelty)

        feasible_ids = [i for i, c in enumerate(candidates) if c.pred_error <= (threshold + margin)]
        near_ids = [i for i, c in enumerate(candidates) if (threshold + margin) < c.pred_error <= (threshold + 2.5 * margin)]
        other_ids = [i for i in range(len(candidates)) if i not in feasible_ids and i not in near_ids]

        feasible_focus = lerp(self.config.accuracy_exploit_start, self.config.accuracy_exploit_end, progress)
        n_feasible_budget = min(len(feasible_ids), int(round(budget * feasible_focus)))
        n_remaining = budget - n_feasible_budget

        feasible_order = sorted(feasible_ids, key=lambda i: err_rank[i])
        chosen = feasible_order[:n_feasible_budget]

        pool = near_ids if near_ids else other_ids
        if n_remaining > 0 and pool:
            weights = 0.75 * err_unc_rank[pool] + 0.25 * nov_rank[pool] + 1e-6
            chosen += weighted_sample_without_replacement(pool, weights, min(n_remaining, len(pool)))

        if len(chosen) < budget:
            leftovers = [i for i in range(len(candidates)) if i not in chosen]
            chosen += leftovers[:budget - len(chosen)]

        chosen = set(chosen)

        selected = []
        rejected = []

        for i, c in enumerate(candidates):
            if i in chosen:
                c.trace["selection"] = "accuracy_only_select"
                selected.append(c)
            else:
                c.trace["selection"] = "proxy_prune"
                rejected.append(c)

        return selected, rejected

    def _constraint_aware_select_for_full_eval(
            self,
            candidates: List[ProxyCandidate],
            budget: int,
    ) -> Tuple[List[ProxyCandidate], List[ProxyCandidate]]:
        progress = min(1.0, self.eval_round / max(self.config.generations, 1))
        threshold = self.config.max_error_constraint
        margin = lerp(0.08, 0.02, progress)

        F = np.asarray([[c.pred_latency_s, c.pred_error] for c in candidates], dtype=float)

        lat_rank = percentile_ranks(F[:, 0])
        err_rank = percentile_ranks(F[:, 1])

        uncertainty = np.asarray([c.latency_unc_s + c.error_unc for c in candidates], dtype=float)
        novelty = np.asarray([c.novelty for c in candidates], dtype=float)

        unc_rank = percentile_ranks(uncertainty)
        nov_rank = percentile_ranks(novelty)

        feasible_ids = [i for i, c in enumerate(candidates) if c.pred_error <= (threshold + margin)]
        near_ids = [i for i, c in enumerate(candidates) if (threshold + margin) < c.pred_error <= (threshold + 2.5 * margin)]
        other_ids = [i for i in range(len(candidates)) if i not in feasible_ids and i not in near_ids]

        feasible_focus = lerp(0.50, 0.75, progress)
        n_feasible_budget = min(len(feasible_ids), int(round(budget * feasible_focus)))
        n_remaining = budget - n_feasible_budget

        feasible_scores = lat_rank + 0.5 * err_rank
        feasible_order = sorted(feasible_ids, key=lambda i: feasible_scores[i])
        chosen = feasible_order[:n_feasible_budget]

        pool = near_ids if near_ids else other_ids
        if n_remaining > 0 and pool:
            weights = 0.55 * unc_rank[pool] + 0.25 * nov_rank[pool] + 0.20 * (1.0 - err_rank[pool]) + 1e-6
            chosen += weighted_sample_without_replacement(pool, weights, min(n_remaining, len(pool)))

        if len(chosen) < budget:
            leftovers = [i for i in range(len(candidates)) if i not in chosen]
            chosen += leftovers[:budget - len(chosen)]

        chosen = set(chosen)

        selected = []
        rejected = []

        for i, c in enumerate(candidates):
            if i in chosen:
                c.trace["selection"] = "constraint_aware_select"
                selected.append(c)
            else:
                c.trace["selection"] = "proxy_prune"
                rejected.append(c)

        return selected, rejected

    def _proxy_eval(self, layers_dict: Dict[str, Any], idx: int) -> ProxyCandidate:
        policy_json = json.dumps(layers_dict, sort_keys=True)
        diffs = {
            k: v
            for k, v in layers_dict.items()
            if self.base_policy.get("layers", {}).get(k) != v
        }

        candidate = ProxyCandidate(
            idx=idx,
            layers_dict=layers_dict,
            policy_json=policy_json,
            trace={
                "idx": idx,
                "start_time": time.time(),
                "mutations": diffs,
                "outcome": "unknown",
                "generation": self.eval_round,
            },
            novelty=self._novelty(layers_dict),
        )

        with self.cache_lock:
            if policy_json in self.exact_evaluation_cache:
                candidate.trace["outcome"] = "cache_hit"
                candidate.model_size_mb = self.size_cache.get(policy_json, 1.0e9)
                candidate.trace["model_size_mb"] = candidate.model_size_mb
                return candidate

        try:
            full_policy = deepcopy(self.base_policy)
            full_policy["layers"] = layers_dict
            policy_artifact = QuantisationPolicy(content=json.dumps(full_policy))

            quantized_model = self.cli.apply_policy(self.model, policy_artifact, self.calib_inputs)
            dag_artifact = self.cli.extract_dag(quantized_model)
            dag = QuantizedDAG.from_json_string(dag_artifact.read())

            candidate.artifact = quantized_model
            candidate.model_size_mb = dag.total_model_parameters_bytes / (1024.0 * 1024.0)
            candidate.trace["model_size_mb"] = candidate.model_size_mb

            with self.cache_lock:
                self.size_cache[candidate.policy_json] = candidate.model_size_mb

            hw_est = self.hw_surrogate.evaluate_surrogate_latency_ns(dag, self.hw_profile)
            candidate.raw_latency_ns = hw_est.total_latency_ns

            acc_est = self.acc_surrogate.evaluate_surrogate_accuracy(dag)
            candidate.raw_acc_pen = acc_est.total_penalty

            candidate.trace["raw_latency_ns"] = candidate.raw_latency_ns
            candidate.trace["raw_acc_pen"] = candidate.raw_acc_pen

            # if hw_est.exceeds_memory or hw_est.unsupported_compute_fraction > 0.40:
            #     candidate.failed = True
            #     candidate.trace["outcome"] = "hard_proxy_prune"
            #     return candidate

        except Exception as e:
            candidate.failed = True
            candidate.trace["outcome"] = "proxy_exception"
            candidate.trace["error_msg"] = str(e)

        return candidate

    def _select_for_full_eval(
            self,
            candidates: List[ProxyCandidate],
            budget: int,
    ) -> Tuple[List[ProxyCandidate], List[ProxyCandidate]]:
        if budget <= 0:
            return [], candidates

        if len(candidates) <= budget:
            self._populate_proxy_predictions(candidates)
            for c in candidates:
                c.trace["selection"] = "all_valid"
            return candidates, []

        self._populate_proxy_predictions(candidates)

        use_hw = self.config.enable_hw_proxy
        use_acc = self.config.enable_acc_proxy

        if use_hw and use_acc:
            return self._constraint_aware_select_for_full_eval(candidates, budget)
        if use_hw and not use_acc:
            return self._latency_only_select_for_full_eval(candidates, budget)
        if use_acc and not use_hw:
            return self._accuracy_only_select_for_full_eval(candidates, budget)
        return self._random_select_for_full_eval(candidates, budget)

    def _compile_candidate(self, candidate: ProxyCandidate) -> ProxyCandidate:
        if candidate.failed or candidate.artifact is None:
            return candidate
        try:
            candidate.compiled_artifact = self.cli.compile_model(candidate.artifact, target=self.target_hardware)
        except Exception as e:
            candidate.failed = True
            candidate.trace["outcome"] = "compile_exception"
            candidate.trace["error_msg"] = str(e)
        return candidate

    def _execute_candidate(self, candidate: ProxyCandidate) -> List[float]:
        fail_res = [1.0e9, 1.0]

        if candidate.failed or candidate.compiled_artifact is None:
            with self.cache_lock:
                self.exact_evaluation_cache[candidate.policy_json] = fail_res
                self.size_cache[candidate.policy_json] = candidate.model_size_mb
            self._write_trace(candidate.trace, fail_res)
            return fail_res

        try:
            def _run_hw_tasks():
                bench_stats = self.cli.benchmark_compiled_model(
                    model=candidate.artifact,
                    compiled_module=candidate.compiled_artifact,
                    inputs=self.inputs,
                    target=self.target_hardware,
                    warmup=3,
                    iterations=10,
                )

                accurate_latency_s = bench_stats.get("median_ns", 1.0e18) / 1.0e9

                _, outputs = self.cli.evaluate_compiled_model(
                    model=candidate.artifact,
                    compiled_module=candidate.compiled_artifact,
                    inputs=self.inputs,
                    target=self.target_hardware,
                )

                return accurate_latency_s, outputs

            if self.config.concurrent_hw_eval:
                hw_latency_s, outputs = _run_hw_tasks()
            else:
                with HW_EXECUTION_LOCK:
                    hw_latency_s, outputs = _run_hw_tasks()

            avg_error = self._measure_error(outputs)
            res = [hw_latency_s, avg_error]
            candidate.trace["outcome"] = "success"

            self.latency_cal.update(max(candidate.raw_latency_ns * 1e-9, 1e-12), max(hw_latency_s, 1e-12))
            self.error_cal.update(max(candidate.raw_acc_pen, 1e-12), max(avg_error, 1e-12))

            archive_record = {
                "policy_json": candidate.policy_json,
                "layers_dict": deepcopy(candidate.layers_dict),
                "F": res,
                "model_size_mb": candidate.model_size_mb,
            }

            with self.cache_lock:
                self.exact_evaluation_cache[candidate.policy_json] = res
                self.size_cache[candidate.policy_json] = candidate.model_size_mb
                self.exact_success_archive[candidate.policy_json] = archive_record

        except Exception as e:
            res = fail_res
            candidate.trace["outcome"] = "execute_exception"
            candidate.trace["error_msg"] = str(e)
            candidate.trace["traceback"] = traceback.format_exc()

            with self.cache_lock:
                self.exact_evaluation_cache[candidate.policy_json] = res
                self.size_cache[candidate.policy_json] = candidate.model_size_mb

        self._write_trace(candidate.trace, res)
        return res

    def _surrogate_result(self, candidate: ProxyCandidate) -> List[float]:
        lat = candidate.pred_latency_s + (0.5 * candidate.latency_unc_s)
        err = candidate.pred_error + (0.5 * candidate.error_unc)

        lat = float(max(lat, 1e-9))
        err = float(np.clip(err, 0.0, 1.0))

        return [lat, err]

    def _evaluate(self, X, out, *args, **kwargs):
        self.eval_round += 1

        population = X[:, 0].tolist()
        n = len(population)
        results = [[1.0e9, 1.0] for _ in range(n)]

        proxy_candidates: List[ProxyCandidate] = []
        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_evals) as executor:
            futures = [executor.submit(self._proxy_eval, layers, idx) for idx, layers in enumerate(population)]
            for future in as_completed(futures):
                proxy_candidates.append(future.result())

        cache_hits = [c for c in proxy_candidates if c.trace.get("outcome") == "cache_hit"]
        failed = [c for c in proxy_candidates if c.failed]
        valid = [c for c in proxy_candidates if not c.failed and c.trace.get("outcome") != "cache_hit"]

        for c in cache_hits:
            res = self.exact_evaluation_cache[c.policy_json]
            results[c.idx] = res
            self._write_trace(c.trace, res)

        do_hil = True
        if self.config.hil_interval == 0:
            do_hil = False
        elif (self.eval_round - 1) % self.config.hil_interval != 0:
            do_hil = False

        if do_hil:
            budget = max(0, self.config.population_size - len(cache_hits))
        else:
            budget = 0
        selected, rejected = self._select_for_full_eval(valid, budget)

        for c in rejected:
            res = self._surrogate_result(c)
            results[c.idx] = res
            c.trace["outcome"] = "proxy_only"
            self._write_trace(c.trace, res)

            if self.config.hil_interval != 1:
                archive_record = {
                    "policy_json": c.policy_json,
                    "layers_dict": deepcopy(c.layers_dict),
                    "F": res,
                    "model_size_mb": c.model_size_mb,
                    "evaluated_via": "proxy"
                }
                with self.cache_lock:
                    if c.policy_json not in self.exact_evaluation_cache:
                        self.exact_success_archive[c.policy_json] = archive_record

        for c in failed:
            res = [1.0e9, 1.0]
            results[c.idx] = res
            self._write_trace(c.trace, res)

        compiled: List[ProxyCandidate] = []
        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_evals) as executor:
            futures = [executor.submit(self._compile_candidate, c) for c in selected]
            for future in as_completed(futures):
                compiled.append(future.result())

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_evals) as executor:
            future_to_idx = {executor.submit(self._execute_candidate, c): c.idx for c in compiled}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception:
                    results[idx] = [1.0e9, 1.0]

        F_out = np.asarray(results, dtype=float)
        out["F"] = F_out
        out["G"] = (F_out[:, 1] - self.config.max_error_constraint).reshape(-1, 1)


class PolicyDuplicateElimination(ElementwiseDuplicateElimination):
    def is_equal(self, a, b):
        return json.dumps(a.X[0], sort_keys=True) == json.dumps(b.X[0], sort_keys=True)


class PolicyMutation(Mutation):
    def __init__(self, cli: ConquerCLI, heuristics: List[str], allowed_precisions: List[str], config: GAConfig):
        super().__init__()
        self.cli = cli
        self.heuristics = heuristics
        self.allowed_precisions = allowed_precisions
        self.config = config
        self.prefer_float = "prefer-float-activations" in heuristics
        self.mutant_cache: Dict[str, List[Dict[str, Any]]] = {}

        self.prec_rank = {
            "INT8": 0,
            "INT16": 1,
            "BF16": 2,
            "FP16": 2,
            "FP32": 3,
            "INT32": 4,
        }

    def _get_mutants(self, layer_name: str) -> List[Dict[str, Any]]:
        if layer_name in self.mutant_cache:
            return self.mutant_cache[layer_name]
        try:
            artifact = self.cli.mutate_layer(layer_name, allowed_precisions=self.allowed_precisions)
            mutants = json.loads(artifact.read())
            self.mutant_cache[layer_name] = mutants
            return mutants
        except Exception:
            return []

    def _act_precision(self, policy: Dict[str, Any]) -> Optional[str]:
        act = policy.get("activation_policy", {})
        prec = act.get("precision")
        if prec is None:
            return None
        return str(prec).upper()

    def _rank(self, policy: Dict[str, Any]) -> int:
        prec = self._act_precision(policy)
        if prec is None:
            return self.prec_rank["FP32"]
        return self.prec_rank.get(prec, self.prec_rank["FP16"])

    def _distance(self, a: Dict[str, Any], b: Dict[str, Any]) -> int:
        return abs(self._rank(a) - self._rank(b))

    def _weighted_choice(self, items: List[Dict[str, Any]], weights: List[float]) -> Dict[str, Any]:
        w = np.asarray(weights, dtype=float)
        w = np.maximum(w, 1e-12)
        w = w / w.sum()
        idx = np.random.choice(len(items), p=w)
        return items[int(idx)]

    def _choose_local_candidate(self, current: Dict[str, Any], candidates: List[Dict[str, Any]], progress: float) -> Dict[str, Any]:
        weights = []

        current_rank = self._rank(current)
        for cand in candidates:
            cand_rank = self._rank(cand)
            dist = abs(cand_rank - current_rank)

            weight = 1.0 / (1.0 + dist)

            if self.prefer_float:
                cand_prec = self._act_precision(cand)
                if cand_prec is None or "F" in cand_prec:
                    weight *= 1.2

            if progress > 0.5 and cand_rank >= current_rank:
                weight *= 1.25

            weights.append(weight)

        return self._weighted_choice(candidates, weights)

    def _choose_global_candidate(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not self.prefer_float:
            return random.choice(candidates)

        weights = []
        for cand in candidates:
            cand_prec = self._act_precision(cand)
            weight = 1.0
            if cand_prec is None or "F" in cand_prec:
                weight *= 1.15
            weights.append(weight)

        return self._weighted_choice(candidates, weights)

    def _repair_individual(self, layers: Dict[str, Any], base_layers: Dict[str, Any], progress: float):
        changed = [k for k in layers.keys() if base_layers.get(k) != layers.get(k)]
        if not changed:
            return

        n_repair = random.randint(1, min(len(changed), 1 if progress < 0.5 else 2))
        repair_layers = random.sample(changed, n_repair)

        for layer_name in repair_layers:
            if random.random() < 0.7:
                layers[layer_name] = deepcopy(base_layers[layer_name])
            else:
                mutants = self._get_mutants(layer_name)
                if mutants:
                    layers[layer_name] = self._choose_local_candidate(layers[layer_name], mutants, progress)

    def _do(self, problem, X, **kwargs):
        progress = min(1.0, getattr(problem, "eval_round", 0) / max(self.config.generations, 1))
        base_layers = getattr(problem, "base_layers", {})

        repair_prob = lerp(0.10, 0.35, progress)
        global_prob = lerp(0.20, 0.05, progress)

        max_mutations = 4 if progress < 0.3 else (3 if progress < 0.7 else 2)

        for i in range(len(X)):
            layers = X[i, 0]
            layer_names = list(layers.keys())
            if not layer_names:
                continue

            if random.random() < repair_prob:
                self._repair_individual(layers, base_layers, progress)
                continue

            num_mutations = random.randint(1, min(max_mutations, len(layer_names)))
            chosen_layers = random.sample(layer_names, num_mutations)

            for layer_name in chosen_layers:
                mutants = self._get_mutants(layer_name)
                if not mutants:
                    continue

                current = layers[layer_name]

                if random.random() < global_prob:
                    layers[layer_name] = self._choose_global_candidate(mutants)
                else:
                    layers[layer_name] = self._choose_local_candidate(current, mutants, progress)

        return X


class PolicySampling(Sampling):
    def __init__(self, base_layers: Dict[str, Any], mutation_op: PolicyMutation, allowed_precisions: List[str]):
        super().__init__()
        self.base_layers = base_layers
        self.mutation_op = mutation_op
        self.allowed_precisions = allowed_precisions

    def _do(self, problem, n_samples, **kwargs):
        X = np.empty((n_samples, 1), dtype=object)

        idx = 0

        if idx < n_samples:
            X[idx, 0] = deepcopy(self.base_layers)
            idx += 1

        for target_prec in self.allowed_precisions:
            if idx >= n_samples:
                break

            pure_policy = deepcopy(self.base_layers)
            for layer_name in pure_policy.keys():
                mutants = self.mutation_op._get_mutants(layer_name)
                chosen = None
                for cand in mutants:
                    act_policy = cand.get("activation_policy", {})
                    if act_policy and str(act_policy.get("precision", "")).upper() == target_prec.upper():
                        chosen = cand
                        break
                if chosen is not None:
                    pure_policy[layer_name] = chosen

            X[idx, 0] = pure_policy
            idx += 1

        remaining = n_samples - idx
        if remaining > 0:
            dummy = np.empty((remaining, 1), dtype=object)
            for i in range(remaining):
                dummy[i, 0] = deepcopy(self.base_layers)

            mutated = self.mutation_op._do(problem, dummy)

            for i in range(remaining):
                X[idx + i, 0] = mutated[i, 0]

        return X


class PolicyCrossover(Crossover):
    def __init__(self):
        super().__init__(2, 2)

    def _do(self, problem, X, **kwargs):
        _, n_matings, _ = X.shape
        Y = np.empty((2, n_matings, 1), dtype=object)

        for i in range(n_matings):
            a = deepcopy(X[0, i, 0])
            b = deepcopy(X[1, i, 0])

            for layer_name in a.keys():
                if random.random() < 0.5:
                    a[layer_name], b[layer_name] = b[layer_name], a[layer_name]

            Y[0, i, 0] = a
            Y[1, i, 0] = b

        return Y


class GenerationArtifactSaver(Callback):
    def __init__(self, output_dir: str, base_policy_dict: Dict[str, Any]):
        super().__init__()
        self.output_dir = output_dir
        self.base_policy_dict = base_policy_dict
        self.start_time = time.time()

    def notify(self, algorithm):
        gen = getattr(algorithm, "n_gen", 0)
        gen_dir = os.path.join(self.output_dir, f"generation_{gen}")
        os.makedirs(gen_dir, exist_ok=True)

        pop = algorithm.pop
        problem = algorithm.problem
        exact_front_records = problem.get_exact_front_records() if problem is not None else []

        summary: Dict[str, Any] = {
            "generation": gen,
            "elapsed_s": time.time() - self.start_time,
            "population_size": len(pop) if pop is not None else 0,
            "pareto_size": len(exact_front_records),
            "search_front_size": len(algorithm.opt) if algorithm.opt is not None else 0,
        }

        if pop is not None and len(pop) > 0:
            F = np.asarray(pop.get("F"), dtype=float)
            summary["population_min"] = F.min(axis=0).tolist()
            summary["population_mean"] = F.mean(axis=0).tolist()

            if problem is not None:
                pop_sizes = []
                for ind in pop:
                    key = json.dumps(ind.X[0], sort_keys=True)
                    if key in problem.size_cache:
                        pop_sizes.append(problem.size_cache[key])

                if pop_sizes:
                    summary["population_best_size_mb"] = float(min(pop_sizes))
                    summary["population_mean_size_mb"] = float(np.mean(pop_sizes))

        if exact_front_records:
            Ff = np.asarray([r["F"] for r in exact_front_records], dtype=float)
            summary["front_min"] = Ff.min(axis=0).tolist()

            front_sizes = [r["model_size_mb"] for r in exact_front_records if r.get("model_size_mb") is not None]
            if front_sizes:
                summary["front_best_size_mb"] = float(min(front_sizes))
                summary["front_mean_size_mb"] = float(np.mean(front_sizes))

            for i, rec in enumerate(exact_front_records):
                pol = deepcopy(self.base_policy_dict)
                pol["layers"] = rec["layers_dict"]
                with open(os.path.join(gen_dir, f"pareto_{i}.json"), "w") as f:
                    json.dump(pol, f, indent=2)

        with open(os.path.join(gen_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        checkpoint_path = os.path.join(self.output_dir, "checkpoint.pkl")
        state_path = os.path.join(self.output_dir, "search_state.pkl")

        if problem is not None:
            with open(state_path, "wb") as f:
                pickle.dump(problem.export_state(), f)

        algorithm.problem = None
        with open(checkpoint_path, "wb") as f:
            pickle.dump(algorithm, f)
        algorithm.problem = problem


class ConquerTermination(Termination):
    def __init__(
            self,
            max_gen: int,
            max_time_s: float,
            stagnation_limit: int,
            mode: str = "either",
            ideal_atol: Optional[List[float]] = None,
            ideal_rtol: Optional[List[float]] = None,
            hv_atol: float = 1e-4,
            hv_rtol: float = 1e-3,
            hv_ref_point: Optional[List[float]] = None,
            hv_norm_ideal: Optional[List[float]] = None,
            hv_norm_nadir: Optional[List[float]] = None,
    ):
        super().__init__()
        self.max_gen = max_gen
        self.max_time_s = max_time_s
        self.stagnation_limit = stagnation_limit
        self.mode = mode.lower()
        if self.mode not in {"fixed", "ideal", "hv", "either", "both"}:
            raise ValueError(f"Unsupported termination mode: {mode}")
        self.start_time = time.time()
        self.printed_stop_message = False

        self.best_ideal = None
        self.ideal_stagnation_counter = 0
        self.ideal_atol = np.asarray(ideal_atol if ideal_atol is not None else [5e-5, 1e-6], dtype=float)
        self.ideal_rtol = np.asarray(ideal_rtol if ideal_rtol is not None else [1e-2, 5e-2], dtype=float)

        self.best_hv = None
        self.hv_stagnation_counter = 0
        self.hv_atol = float(hv_atol)
        self.hv_rtol = float(hv_rtol)
        self.hv_ref_point = np.asarray(hv_ref_point if hv_ref_point is not None else [1.1, 1.1], dtype=float)
        self.hv_norm_ideal = None if hv_norm_ideal is None else np.asarray(hv_norm_ideal, dtype=float)
        self.hv_norm_nadir = None if hv_norm_nadir is None else np.asarray(hv_norm_nadir, dtype=float)

    def _get_front_F(self, algorithm) -> Optional[np.ndarray]:
        problem = getattr(algorithm, "problem", None)
        if problem is not None and hasattr(problem, "get_exact_front_F"):
            F = problem.get_exact_front_F()
            if F is not None and len(F) > 0:
                return F

        if algorithm.opt is None or len(algorithm.opt) == 0:
            return None
        F = np.asarray(algorithm.opt.get("F"), dtype=float)
        if F.ndim != 2 or F.shape[0] == 0:
            return None
        mask = np.all(np.isfinite(F), axis=1)
        F = F[mask]
        return F if len(F) > 0 else None

    def _get_population_F(self, algorithm) -> Optional[np.ndarray]:
        problem = getattr(algorithm, "problem", None)
        if problem is not None and hasattr(problem, "get_exact_archive_F"):
            F = problem.get_exact_archive_F()
            if F is not None and len(F) > 0:
                return F

        if algorithm.pop is None or len(algorithm.pop) == 0:
            return None
        F = np.asarray(algorithm.pop.get("F"), dtype=float)
        if F.ndim != 2 or F.shape[0] == 0:
            return None
        mask = np.all(np.isfinite(F), axis=1)
        F = F[mask]
        return F if len(F) > 0 else None

    def _update_ideal(self, front_F: np.ndarray):
        current_ideal = front_F.min(axis=0)
        if self.best_ideal is None:
            self.best_ideal = current_ideal.copy()
            self.ideal_stagnation_counter = 0
            return

        delta = self.best_ideal - current_ideal
        threshold = np.maximum(self.ideal_atol, np.abs(self.best_ideal) * self.ideal_rtol)

        if np.any(delta > threshold):
            self.best_ideal = np.minimum(self.best_ideal, current_ideal)
            self.ideal_stagnation_counter = 0
        else:
            self.ideal_stagnation_counter += 1

    def _compute_normalized_hv(self, front_F: np.ndarray, pop_F: np.ndarray) -> Optional[float]:
        if front_F is None or pop_F is None or len(front_F) == 0 or len(pop_F) == 0:
            return None

        if self.hv_norm_ideal is None:
            self.hv_norm_ideal = pop_F.min(axis=0)
        if self.hv_norm_nadir is None:
            self.hv_norm_nadir = pop_F.max(axis=0)

        denom = self.hv_norm_nadir - self.hv_norm_ideal
        denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)

        F_norm = (front_F - self.hv_norm_ideal) / denom
        F_norm = np.clip(F_norm, 0.0, 1.0)

        hv = HV(ref_point=self.hv_ref_point)
        return float(hv(F_norm))

    def _update_hv(self, front_F: np.ndarray, pop_F: np.ndarray):
        current_hv = self._compute_normalized_hv(front_F, pop_F)

        if current_hv is None:
            self.hv_stagnation_counter += 1
            return

        if self.best_hv is None:
            self.best_hv = current_hv
            self.hv_stagnation_counter = 0
            return

        threshold = max(self.hv_atol, abs(self.best_hv) * self.hv_rtol)

        if (current_hv - self.best_hv) > threshold:
            self.best_hv = current_hv
            self.hv_stagnation_counter = 0
        else:
            self.hv_stagnation_counter += 1

    def _emit_stop_message(self, ideal_progress: float, hv_progress: float):
        if self.printed_stop_message:
            return

        reason = None
        if self.mode == "ideal" and ideal_progress >= 1.0:
            reason = f"ideal stagnation for {self.stagnation_limit} generations"
        elif self.mode == "hv" and hv_progress >= 1.0:
            reason = f"hypervolume stagnation for {self.stagnation_limit} generations"
        elif self.mode == "either":
            if ideal_progress >= 1.0 and hv_progress >= 1.0:
                reason = f"ideal and hypervolume stagnation for {self.stagnation_limit} generations"
            elif ideal_progress >= 1.0:
                reason = f"ideal stagnation for {self.stagnation_limit} generations"
            elif hv_progress >= 1.0:
                reason = f"hypervolume stagnation for {self.stagnation_limit} generations"
        elif self.mode == "both" and ideal_progress >= 1.0 and hv_progress >= 1.0:
            reason = f"ideal and hypervolume stagnation for {self.stagnation_limit} generations"

        if reason is not None:
            print(f"\n[*] Early stopping: {reason}.")
            self.printed_stop_message = True

    def _update(self, algorithm):
        elapsed = time.time() - self.start_time
        current_gen = getattr(algorithm, "n_gen", 0)

        front_F = self._get_front_F(algorithm)
        pop_F = self._get_population_F(algorithm)

        if front_F is not None and self.mode != "fixed":
            if self.mode in {"ideal", "either", "both"}:
                self._update_ideal(front_F)
            if self.mode in {"hv", "either", "both"}:
                self._update_hv(front_F, pop_F)

        perc_gen = current_gen / max(self.max_gen, 1)
        perc_time = elapsed / max(self.max_time_s, 1.0)

        if self.mode == "fixed":
            perc_stag = 0.0
        else:
            ideal_progress = self.ideal_stagnation_counter / max(self.stagnation_limit, 1)
            hv_progress = self.hv_stagnation_counter / max(self.stagnation_limit, 1)

            if self.mode == "ideal":
                perc_stag = ideal_progress
            elif self.mode == "hv":
                perc_stag = hv_progress
            elif self.mode == "either":
                perc_stag = max(ideal_progress, hv_progress)
            else:
                perc_stag = min(ideal_progress, hv_progress)

            self._emit_stop_message(ideal_progress, hv_progress)
        return max(perc_gen, perc_time, perc_stag)


def _extract_supported_precisions(hw_profile: HardwareProfile) -> List[str]:
    supported = set()
    for domain in hw_profile.compute_domains:
        for precision, profile in domain.compute_capabilities.performance_profiles.items():
            if profile.execution_support or profile.storage_support:
                if precision.value.upper() != "FP64":
                    supported.add(precision.value)
    supported.add("FP32")
    return sorted(supported)


def _write_final_summary(output_dir: str, result, termination: ConquerTermination, problem: ConquerProblem):
    summary: Dict[str, Any] = {
        "elapsed_s": time.time() - termination.start_time,
        "pareto_size": 0,
        "normalized_hv": None,
        "best_latency_s": None,
        "best_error": None,
        "best_model_size_mb": None,
    }

    exact_front_records = problem.get_exact_front_records()
    exact_front_F = problem.get_exact_front_F()
    exact_archive_F = problem.get_exact_archive_F()

    if exact_front_records and exact_front_F is not None:
        summary["pareto_size"] = len(exact_front_records)
        summary["best_latency_s"] = float(exact_front_F[:, 0].min())
        summary["best_error"] = float(exact_front_F[:, 1].min())

        front_sizes = [r["model_size_mb"] for r in exact_front_records if r.get("model_size_mb") is not None]
        if front_sizes:
            summary["best_model_size_mb"] = float(min(front_sizes))

        if exact_archive_F is not None and len(exact_archive_F) > 0:
            try:
                summary["normalized_hv"] = termination._compute_normalized_hv(exact_front_F, exact_archive_F)
            except Exception:
                summary["normalized_hv"] = None

    with open(os.path.join(output_dir, "final_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def optimize_from_strings(
        cli_path: str,
        target_hardware: str,
        base_policy_str: str,
        hw_profile_str: str,
        model_str: str,
        inputs: List[np.ndarray],
        calib_inputs: List[np.ndarray],
        config: GAConfig,
):
    os.makedirs(config.output_dir, exist_ok=True)

    cli = ConquerCLI(cli_path)
    base_policy_dict = json.loads(base_policy_str)
    base_layers = base_policy_dict.get("layers", {})
    hw_profile = HardwareProfile.from_dict(json.loads(hw_profile_str))

    allowed_precisions = _extract_supported_precisions(hw_profile)
    print(f"[*] Allowed precisions: {allowed_precisions}")

    problem = ConquerProblem(
        cli=cli,
        base_policy_dict=base_policy_dict,
        model=MLIRModel(content=model_str),
        inputs=inputs,
        calib_inputs=calib_inputs,
        target_hardware=target_hardware,
        hardware_profile=hw_profile,
        config=config,
    )

    mutation_op = PolicyMutation(cli, config.guidance_heuristics, allowed_precisions, config)

    checkpoint_path = os.path.join(config.output_dir, "checkpoint.pkl")
    state_path = os.path.join(config.output_dir, "search_state.pkl")

    if config.resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            algorithm = pickle.load(f)
        algorithm.problem = problem

        if os.path.exists(state_path):
            with open(state_path, "rb") as f:
                problem.import_state(pickle.load(f))

        print(f"[*] Resuming from generation {algorithm.n_gen}")
    else:
        algorithm = NSGA2(
            pop_size=config.population_size,
            n_offsprings=config.n_offsprings,
            sampling=PolicySampling(base_layers, mutation_op, allowed_precisions),
            crossover=PolicyCrossover(),
            mutation=mutation_op,
            eliminate_duplicates=PolicyDuplicateElimination(),
        )

    termination = ConquerTermination(
        max_gen=config.generations,
        max_time_s=config.timeout_ga_s,
        stagnation_limit=config.stagnation_limit,
        mode=config.termination_mode,
        ideal_atol=config.ideal_atol,
        ideal_rtol=config.ideal_rtol,
        hv_atol=config.hv_atol,
        hv_rtol=config.hv_rtol,
        hv_ref_point=config.hv_ref_point,
        hv_norm_ideal=config.hv_norm_ideal,
        hv_norm_nadir=config.hv_norm_nadir,
    )

    callback = GenerationArtifactSaver(config.output_dir, base_policy_dict)

    print(
        f"[*] Starting search: "
        f"pop={config.population_size}, "
        f"offsprings={config.n_offsprings}, "
        f"gens={config.generations}, "
        f"error<={config.max_error_constraint}"
    )

    res = minimize(
        problem=problem,
        algorithm=algorithm,
        termination=termination,
        callback=callback,
        seed=config.random_seed,
        verbose=True,
        save_history=False,
    )

    print("\n[*] Search finished")
    _write_final_summary(config.output_dir, res, termination, problem)

    exact_front_records = problem.get_exact_front_records()

    if not exact_front_records:
        print("[!] No exact Pareto solutions found. Extracting best surrogate solutions instead.")
        if res.opt is None or len(res.opt) == 0:
            print("[!] No surrogate solutions survived either.")
            return

        for i, ind in enumerate(res.opt):
            f = ind.F
            print(f"  Surrogate Solution {i}: latency={f[0]:.6f}s error={f[1]:.6f}")
            policy = deepcopy(base_policy_dict)
            policy["layers"] = ind.X[0]
            with open(os.path.join(config.output_dir, f"surrogate_solution_{i}.json"), "w") as fp:
                json.dump(policy, fp, indent=2)
        return

    print(f"[*] Exact Pareto front size: {len(exact_front_records)}")
    for i, rec in enumerate(exact_front_records):
        f = rec["F"]
        print(
            f"  Solution {i}: "
            f"latency={f[0]:.6f}s "
            f"error={f[1]:.6f} "
            f"size={rec['model_size_mb']:.3f}MB"
        )
        policy = deepcopy(base_policy_dict)
        policy["layers"] = rec["layers_dict"]
        with open(os.path.join(config.output_dir, f"pareto_solution_{i}.json"), "w") as fp:
            json.dump(policy, fp, indent=2)


def optimize_from_files(
        cli_path: str,
        target_hardware: str,
        base_policy_path: str,
        hw_profile_path: str,
        model_path: str,
        input_paths: List[str],
        calib_paths: List[str],
        config: GAConfig,
):
    with open(base_policy_path, "r") as f:
        base_policy_str = f.read()
    with open(hw_profile_path, "r") as f:
        hw_profile_str = f.read()
    with open(model_path, "r") as f:
        model_str = f.read()

    inputs = [np.load(p) for p in input_paths]
    calib_inputs = [np.load(p) for p in calib_paths]

    optimize_from_strings(
        cli_path=cli_path,
        target_hardware=target_hardware,
        base_policy_str=base_policy_str,
        hw_profile_str=hw_profile_str,
        model_str=model_str,
        inputs=inputs,
        calib_inputs=calib_inputs,
        config=config,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ConQuER hardware-aware HIL GA")

    parser.add_argument("--cli", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--hw", required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--calib", nargs="+", required=True)

    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--offsprings", type=int, default=96)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--stagnation", type=int, default=12)
    parser.add_argument("--timeout-eval", type=float, default=60.0)
    parser.add_argument("--timeout-ga", type=float, default=21600.0)
    parser.add_argument("--max-concurrent-evals", type=int, default=6)
    parser.add_argument("--concurrent-hw-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", default="ga_output")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--hil-interval", type=int, default=1, help="Run HIL every N generations. 0 means purely proxy.")

    parser.add_argument("--top-n", type=int, default=1)
    parser.add_argument("--max-error-constraint", type=float, default=0.5)

    parser.add_argument("--termination-mode", choices=["fixed", "ideal", "hv", "either", "both"], default="either")
    parser.add_argument("--ideal-atol", nargs=2, type=float, default=[5e-5, 1e-6])
    parser.add_argument("--ideal-rtol", nargs=2, type=float, default=[1e-2, 5e-2])
    parser.add_argument("--hv-atol", type=float, default=1e-4)
    parser.add_argument("--hv-rtol", type=float, default=1e-3)
    parser.add_argument("--hv-ref-point", nargs=2, type=float, default=[1.1, 1.1])
    parser.add_argument("--hv-norm-ideal", nargs=2, type=float, default=None)
    parser.add_argument("--hv-norm-nadir", nargs=2, type=float, default=None)

    parser.add_argument("--mutation-start", type=float, default=0.20)
    parser.add_argument("--mutation-end", type=float, default=0.05)
    parser.add_argument("--explore-start", type=float, default=0.20)
    parser.add_argument("--explore-end", type=float, default=0.05)
    
    parser.add_argument("--latency-exploit-start", type=float, default=0.50)
    parser.add_argument("--latency-exploit-end", type=float, default=0.75)
    parser.add_argument("--accuracy-exploit-start", type=float, default=0.50)
    parser.add_argument("--accuracy-exploit-end", type=float, default=0.75)

    parser.add_argument("--disable-hw-proxy", action="store_true")
    parser.add_argument("--disable-acc-proxy", action="store_true")

    args = parser.parse_args()

    if len(args.inputs) == 1 and os.path.isdir(args.inputs[0]):
        args.inputs = sorted(glob.glob(os.path.join(args.inputs[0], "*.npy")))
    if len(args.calib) == 1 and os.path.isdir(args.calib[0]):
        args.calib = sorted(glob.glob(os.path.join(args.calib[0], "*.npy")))

    config = GAConfig(
        random_seed=args.seed,
        population_size=args.pop_size,
        n_offsprings=args.offsprings,
        generations=args.generations,
        timeout_per_eval_s=args.timeout_eval,
        timeout_ga_s=args.timeout_ga,
        max_concurrent_evals=args.max_concurrent_evals,
        concurrent_hw_eval=args.concurrent_hw_eval,
        output_dir=args.out_dir,
        resume=args.resume,
        hil_interval=args.hil_interval,
        top_n=args.top_n,
        max_error_constraint=args.max_error_constraint,
        stagnation_limit=args.stagnation,
        termination_mode=args.termination_mode,
        ideal_atol=args.ideal_atol,
        ideal_rtol=args.ideal_rtol,
        hv_atol=args.hv_atol,
        hv_rtol=args.hv_rtol,
        hv_ref_point=args.hv_ref_point,
        hv_norm_ideal=args.hv_norm_ideal,
        hv_norm_nadir=args.hv_norm_nadir,
        mutation_frac_start=args.mutation_start,
        mutation_frac_end=args.mutation_end,
        exploration_frac_start=args.explore_start,
        exploration_frac_end=args.explore_end,
        latency_exploit_start=args.latency_exploit_start,
        latency_exploit_end=args.latency_exploit_end,
        accuracy_exploit_start=args.accuracy_exploit_start,
        accuracy_exploit_end=args.accuracy_exploit_end,
        enable_hw_proxy=not args.disable_hw_proxy,
        enable_acc_proxy=not args.disable_acc_proxy,
    )

    optimize_from_files(
        cli_path=args.cli,
        target_hardware=args.target,
        base_policy_path=args.policy,
        hw_profile_path=args.hw,
        model_path=args.model,
        input_paths=args.inputs,
        calib_paths=args.calib,
        config=config,
    )
