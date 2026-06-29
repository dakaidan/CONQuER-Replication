from dataclasses import dataclass
from enum import Enum
from typing import Optional

from hardware_profile import (
    HardwareProfile, Precision, DeviceClass, EngineType, ComputeDomain,
    MemoryBin, BoundState, PerformanceProfile
)
from model_proxy import QuantizedDAG, DAGNode, OpCategory, OpKind


# ------------------------------------------------------------------------------
# Ablation / configuration
# ------------------------------------------------------------------------------

@dataclass
class CostModelConfig:
    """Toggleable features for ablation studies."""
    enable_memory_latency: bool = True
    enable_compute_latency: bool = True
    enable_dispatch_overhead: bool = True
    enable_cast_penalties: bool = True
    enable_empirical_overrides: bool = True
    enable_support_penalties: bool = True

    enable_kind_efficiency: bool = True
    enable_alignment_penalties: bool = True
    enable_layout_penalties: bool = True


# ------------------------------------------------------------------------------
# Support structures
# ------------------------------------------------------------------------------

class PrecisionSupportKind(Enum):
    Native = "Native"
    Compatible = "Compatible"
    Unknown = "Unknown"
    Unsupported = "Unsupported"


@dataclass
class EffectiveBandwidths:
    l1_bytes_per_ns: float = 0.0
    l2_bytes_per_ns: float = 0.0
    l3_bytes_per_ns: float = 0.0
    dram_bytes_per_ns: float = 0.0


@dataclass
class CacheCapacities:
    max_l1_bytes: int = 0
    max_l2_bytes: int = 0
    l3_bytes: int = 0
    main_memory_bytes: int = 0


@dataclass
class NodeTraffic:
    activation_input_bytes: int = 0
    constant_input_bytes: int = 0
    total_input_bytes: int = 0
    output_bytes: int = 0
    total_traffic_bytes: int = 0
    working_set_bytes: int = 0
    output_elements: int = 0


@dataclass
class SelectedPerformance:
    domain: Optional[ComputeDomain] = None
    profile: Optional[PerformanceProfile] = None
    ops_per_ns: float = 0.0


@dataclass
class SurrogateEstimate:
    total_latency_ns: float = 0.0
    cast_fraction: float = 0.0
    unsupported_compute_fraction: float = 0.0
    memory_pressure_ratio: float = 0.0
    total_nodes: int = 0
    cast_nodes: int = 0
    compute_nodes: int = 0
    exceeds_memory: bool = False


# ------------------------------------------------------------------------------
# Surrogate cost model
# ------------------------------------------------------------------------------

class SurrogateCostModel:
    """
    Notes:
    - The hardware JSON field names say '*_bandwidth_gbps', but the current codebase
      treats them numerically like GB/s == bytes/ns. This surrogate preserves that
      behavior for compatibility.
    - For compute nodes, we allow matrix-engine peaks.
    - For elementwise / cast / memory ops, we intentionally use vector-style throughput
      so we do not accidentally apply tensor-core TOPS to scalar/vector workloads.
    """

    def __init__(self, config: Optional[CostModelConfig] = None):
        self.config = config if config is not None else CostModelConfig()

    # --------------------------------------------------------------------------
    # Precision helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def precision_bit_width(precision: Optional[Precision]) -> int:
        if precision is None:
            return 32
        if precision == Precision.INT4:
            return 4
        if precision in (Precision.INT8, Precision.FP8_E4M3, Precision.FP8_E5M2):
            return 8
        if precision in (Precision.INT16, Precision.FP16, Precision.BF16):
            return 16
        if precision == Precision.FP64:
            return 64
        return 32

    @staticmethod
    def is_float_precision(precision: Optional[Precision]) -> bool:
        if precision is None:
            return False
        return precision in (
            Precision.FP8_E4M3, Precision.FP8_E5M2,
            Precision.FP16, Precision.BF16,
            Precision.FP32, Precision.FP64
        )

    # --------------------------------------------------------------------------
    # Default hardware assumptions
    # --------------------------------------------------------------------------

    @staticmethod
    def default_clock_ghz(device_class: DeviceClass) -> float:
        return {
            DeviceClass.CPU: 2.8,
            DeviceClass.GPU: 1.5,
            DeviceClass.NPU: 1.0,
            DeviceClass.DSP: 0.8,
        }.get(device_class, 1.0)

    @staticmethod
    def default_dram_bandwidth_bytes_per_ns(device_class: DeviceClass) -> float:
        return {
            DeviceClass.CPU: 50.0,
            DeviceClass.GPU: 250.0,
            DeviceClass.NPU: 40.0,
            DeviceClass.DSP: 20.0,
        }.get(device_class, 50.0)

    @staticmethod
    def default_dispatch_overhead_ns(device_class: DeviceClass, category: OpCategory) -> float:
        overheads = {
            DeviceClass.CPU: {
                OpCategory.Compute: 15.0,
                OpCategory.Elementwise: 10.0,
                OpCategory.MemoryMovement: 10.0,
                OpCategory.Cast: 30.0,
            },
            DeviceClass.GPU: {
                OpCategory.Compute: 200.0,
                OpCategory.Elementwise: 150.0,
                OpCategory.MemoryMovement: 150.0,
                OpCategory.Cast: 300.0,
            },
            DeviceClass.NPU: {
                OpCategory.Compute: 50.0,
                OpCategory.Elementwise: 40.0,
                OpCategory.MemoryMovement: 40.0,
                OpCategory.Cast: 100.0,
            },
            DeviceClass.DSP: {
                OpCategory.Compute: 40.0,
                OpCategory.Elementwise: 30.0,
                OpCategory.MemoryMovement: 30.0,
                OpCategory.Cast: 80.0,
            },
        }
        return overheads.get(device_class, {}).get(category, 50.0)

    # --------------------------------------------------------------------------
    # Hardware support classification
    # --------------------------------------------------------------------------

    @staticmethod
    def has_execution_support(hw: HardwareProfile, precision: Precision) -> bool:
        for domain in hw.compute_domains:
            prof = domain.compute_capabilities.performance_profiles.get(precision)
            if prof and prof.execution_support:
                return True
        return False

    @staticmethod
    def has_storage_support(hw: HardwareProfile, precision: Precision) -> bool:
        for domain in hw.compute_domains:
            prof = domain.compute_capabilities.performance_profiles.get(precision)
            if prof and (prof.storage_support or prof.execution_support):
                return True
        return False

    @staticmethod
    def profile_explicitly_mentions_precision(hw: HardwareProfile, precision: Precision) -> bool:
        for domain in hw.compute_domains:
            if precision in domain.compute_capabilities.performance_profiles:
                return True
        return False

    @staticmethod
    def profile_is_sparse(hw: HardwareProfile) -> bool:
        explicit_profiles = 0
        native_profiles = 0
        quantitative_profiles = 0

        for domain in hw.compute_domains:
            for prof in domain.compute_capabilities.performance_profiles.values():
                explicit_profiles += 1
                if prof.execution_support or prof.storage_support:
                    native_profiles += 1
                if (
                        prof.peak_tops > 0.0 or
                        (prof.vector_width_elements is not None and prof.vector_width_elements > 0) or
                        (prof.native_matrix_shape is not None)
                ):
                    quantitative_profiles += 1

        return explicit_profiles < 4 or native_profiles < 2 or quantitative_profiles < 2

    def classify_precision_support(
            self,
            hw: HardwareProfile,
            node: DAGNode,
            precision: Optional[Precision],
            is_accumulator: bool
    ) -> PrecisionSupportKind:
        if precision is None:
            return PrecisionSupportKind.Native

        if self.has_execution_support(hw, precision):
            return PrecisionSupportKind.Native

        if is_accumulator and precision == Precision.INT32:
            for input_stat in node.inputs:
                if input_stat.dtype in (Precision.INT4, Precision.INT8, Precision.INT16) and \
                        self.has_execution_support(hw, input_stat.dtype):
                    return PrecisionSupportKind.Compatible

        if not self.profile_explicitly_mentions_precision(hw, precision):
            return PrecisionSupportKind.Unknown

        if self.profile_is_sparse(hw):
            return PrecisionSupportKind.Unknown

        return PrecisionSupportKind.Unsupported

    # --------------------------------------------------------------------------
    # Throughput derivation
    # --------------------------------------------------------------------------

    def fallback_ops_per_ns(self, hw: HardwareProfile, precision: Precision) -> float:
        class_base = {
            DeviceClass.CPU: 16.0,
            DeviceClass.GPU: 64.0,
            DeviceClass.NPU: 64.0,
            DeviceClass.DSP: 32.0,
        }.get(hw.device_class, 16.0)

        bits = max(self.precision_bit_width(precision), 1)
        width_scale = 32.0 / float(bits)
        return max(1.0, class_base * width_scale)

    def derive_vector_ops_per_ns_from_domain(
            self,
            hw: HardwareProfile,
            domain: ComputeDomain,
            precision: Precision,
            profile: Optional[PerformanceProfile] = None
    ) -> float:
        ghz = self.default_clock_ghz(hw.device_class)
        units = float(max(domain.compute_units_count, 1))

        lanes = 0
        if profile and profile.vector_width_elements is not None and profile.vector_width_elements > 0:
            lanes = int(profile.vector_width_elements)
        elif domain.simd_execution_width > 0:
            # simd_execution_width is treated as bytes in current extractor.
            lanes = max(1, (domain.simd_execution_width * 8) // max(self.precision_bit_width(precision), 1))

        if lanes <= 0:
            bits = max(self.precision_bit_width(precision), 1)
            lanes = max(1, 128 // bits)

        return max(1.0, float(lanes) * units * ghz)

    def derive_ops_per_ns_from_profile(
            self,
            hw: HardwareProfile,
            domain: ComputeDomain,
            profile: PerformanceProfile,
            precision: Precision
    ) -> float:
        if profile.peak_tops > 0.0:
            return float(profile.peak_tops) * 1000.0

        ghz = self.default_clock_ghz(hw.device_class)
        units = float(max(domain.compute_units_count, 1))

        if profile.engine_type == EngineType.MATRIX and profile.native_matrix_shape:
            shape = profile.native_matrix_shape
            macs_per_issue = float(max(shape.m, 1) * max(shape.n, 1) * max(shape.k, 1))
            # Convert MACs/issue into ops/issue for consistency with estimated_compute_ops.
            return max(1.0, 2.0 * macs_per_issue * units * ghz)

        return self.derive_vector_ops_per_ns_from_domain(hw, domain, precision, profile)

    def best_compute_performance_for_precision(self, hw: HardwareProfile, precision: Precision) -> SelectedPerformance:
        best = SelectedPerformance()

        for domain in hw.compute_domains:
            prof = domain.compute_capabilities.performance_profiles.get(precision)
            if not prof:
                continue

            candidate = self.derive_ops_per_ns_from_profile(hw, domain, prof, precision)
            if not prof.execution_support:
                candidate *= 0.3

            if candidate > best.ops_per_ns:
                best = SelectedPerformance(domain=domain, profile=prof, ops_per_ns=candidate)

        if best.ops_per_ns <= 0.0:
            best.ops_per_ns = self.fallback_ops_per_ns(hw, precision)

        return best

    def best_vector_ops_per_ns_for_precision(self, hw: HardwareProfile, precision: Precision) -> float:
        best = 0.0

        for domain in hw.compute_domains:
            prof = domain.compute_capabilities.performance_profiles.get(precision)
            if not prof:
                continue

            # Intentionally ignore matrix TOPS here for non-matrix workloads.
            if prof.engine_type in (EngineType.VECTOR, EngineType.SCALAR):
                candidate = self.derive_ops_per_ns_from_profile(hw, domain, prof, precision)
            else:
                candidate = self.derive_vector_ops_per_ns_from_domain(hw, domain, precision, prof)

            if not prof.execution_support:
                candidate *= 0.3

            best = max(best, candidate)

        return best if best > 0.0 else self.fallback_ops_per_ns(hw, precision)

    # --------------------------------------------------------------------------
    # Bandwidth / capacities
    # --------------------------------------------------------------------------

    def derive_bandwidths(self, hw: HardwareProfile) -> EffectiveBandwidths:
        dram = float(hw.global_memory_hierarchy.main_memory_bandwidth_gbps)
        if dram <= 0.0:
            dram = self.default_dram_bandwidth_bytes_per_ns(hw.device_class)

        explicit_l3 = float(hw.global_memory_hierarchy.l3_bandwidth_gbps)

        # Conservative class-dependent ratios when explicit cache bandwidths are absent.
        if hw.device_class == DeviceClass.CPU:
            l3 = explicit_l3 if explicit_l3 > 0.0 else dram * 2.0
            l2 = max(dram * 4.0, l3 * 2.0)
            l1 = max(dram * 8.0, l2 * 2.0)
        elif hw.device_class == DeviceClass.GPU:
            l3 = explicit_l3 if explicit_l3 > 0.0 else dram * 2.0
            l2 = max(dram * 4.0, l3 * 2.0)
            l1 = max(dram * 8.0, l2 * 2.0)
        elif hw.device_class == DeviceClass.NPU:
            l3 = explicit_l3 if explicit_l3 > 0.0 else dram * 1.5
            l2 = max(dram * 3.0, l3 * 1.5)
            l1 = max(dram * 6.0, l2 * 1.5)
        else:
            l3 = explicit_l3 if explicit_l3 > 0.0 else dram * 1.5
            l2 = max(dram * 2.5, l3 * 1.5)
            l1 = max(dram * 4.0, l2 * 1.5)

        return EffectiveBandwidths(
            l1_bytes_per_ns=max(1.0, l1),
            l2_bytes_per_ns=max(1.0, l2),
            l3_bytes_per_ns=max(1.0, l3),
            dram_bytes_per_ns=max(1.0, dram)
        )

    def derive_cache_capacities(self, hw: HardwareProfile) -> CacheCapacities:
        max_l1 = 0
        max_l2 = 0

        for domain in hw.compute_domains:
            lm = domain.local_memory
            l1_kb = (
                    max(0, lm.l1_cache_hardware_kb) +
                    max(0, lm.l1_scratchpad_software_kb) +
                    (max(0, lm.registers_per_cu_kb) // 2)
            )
            l2_mb = max(0.0, lm.l2_cache_shared_mb)

            max_l1 = max(max_l1, int(l1_kb * 1024))
            max_l2 = max(max_l2, int(l2_mb * 1024.0 * 1024.0))

        l3_bytes = int(max(0.0, hw.global_memory_hierarchy.l3_cache_total_mb) * 1024.0 * 1024.0)
        main_memory_bytes = int(max(0.0, hw.global_memory_hierarchy.main_memory_gb) * 1024.0 * 1024.0 * 1024.0)

        return CacheCapacities(
            max_l1_bytes=max_l1,
            max_l2_bytes=max_l2,
            l3_bytes=l3_bytes,
            main_memory_bytes=main_memory_bytes
        )

    def classify_memory_bin(self, working_set_bytes: int, caps: CacheCapacities) -> MemoryBin:
        if caps.max_l1_bytes > 0 and working_set_bytes <= (caps.max_l1_bytes // 2):
            return MemoryBin.L1_RESIDENT
        if caps.max_l2_bytes > 0 and working_set_bytes <= (caps.max_l2_bytes // 2):
            return MemoryBin.L2_RESIDENT
        if caps.l3_bytes > 0 and working_set_bytes <= (caps.l3_bytes // 2):
            return MemoryBin.L3_RESIDENT
        return MemoryBin.DRAM_BOUND

    def bandwidth_for_bin(self, bandwidths: EffectiveBandwidths, memory_bin: MemoryBin) -> float:
        if memory_bin == MemoryBin.L1_RESIDENT:
            return bandwidths.l1_bytes_per_ns
        if memory_bin == MemoryBin.L2_RESIDENT:
            return bandwidths.l2_bytes_per_ns
        if memory_bin == MemoryBin.L3_RESIDENT:
            return bandwidths.l3_bytes_per_ns
        return bandwidths.dram_bytes_per_ns

    # --------------------------------------------------------------------------
    # Traffic derivation
    # --------------------------------------------------------------------------

    def derive_node_traffic(self, node: DAGNode) -> NodeTraffic:
        t = NodeTraffic(output_bytes=node.total_output_bytes)

        for input_stat in node.inputs:
            t.total_input_bytes += input_stat.bytes
            if input_stat.is_constant:
                t.constant_input_bytes += input_stat.bytes
            else:
                t.activation_input_bytes += input_stat.bytes

        if node.output_elements > 0:
            t.output_elements = node.output_elements
        else:
            bits = self.precision_bit_width(node.output_type)
            if bits > 0:
                t.output_elements = (t.output_bytes * 8) // bits

        # Pure view-like ops should be nearly free unless they are marked as layout-changing.
        if node.is_view_like and not node.is_layout_changing:
            t.output_bytes = 0
            t.total_traffic_bytes = 0
            t.working_set_bytes = 0
            return t

        t.total_traffic_bytes = t.total_input_bytes + t.output_bytes
        t.working_set_bytes = t.activation_input_bytes + t.constant_input_bytes + t.output_bytes
        return t

    # --------------------------------------------------------------------------
    # Op / work estimation helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def _product(values) -> int:
        result = 1
        for v in values:
            try:
                result *= int(v)
            except Exception:
                continue
        return result

    def _input_num_elements(self, node: DAGNode) -> int:
        total = 0
        for inp in node.inputs:
            if inp.num_elements > 0:
                total += inp.num_elements
            elif inp.bytes > 0:
                bits = self.precision_bit_width(inp.dtype)
                total += int((inp.bytes * 8) // max(bits, 1))
        return total

    def choose_compute_precision(self, node: DAGNode) -> Precision:
        if node.inputs:
            best = node.inputs[0].dtype
            best_bits = self.precision_bit_width(best)
            for input_stat in node.inputs:
                bits = self.precision_bit_width(input_stat.dtype)
                if bits < best_bits:
                    best = input_stat.dtype
                    best_bits = bits
            return best

        if node.accumulator_type is not None:
            return node.accumulator_type

        return node.output_type

    def estimate_elementwise_work(self, node: DAGNode, traffic: NodeTraffic) -> float:
        output_elems = float(max(traffic.output_elements, 1))
        input_elems = float(max(self._input_num_elements(node), int(output_elems)))

        if node.kind in (
                OpKind.Exp, OpKind.Log, OpKind.Tanh, OpKind.Sigmoid,
                OpKind.Rsqrt, OpKind.Reciprocal, OpKind.Table
        ):
            return output_elems * 8.0

        if node.kind == OpKind.ReduceProduct:
            return input_elems * 2.0

        if node.kind in (OpKind.ReduceSum, OpKind.ReduceMax, OpKind.ReduceMin):
            return input_elems

        if node.kind in (OpKind.Add, OpKind.Sub, OpKind.Mul, OpKind.Maximum, OpKind.Minimum, OpKind.Clamp):
            return output_elems

        if "reduce" in node.op_name.lower():
            return input_elems

        if any(x in node.op_name.lower() for x in ["exp", "log", "sigmoid", "tanh", "rsqrt", "reciprocal"]):
            return output_elems * 8.0

        return output_elems

    def estimate_cast_work(self, node: DAGNode, traffic: NodeTraffic) -> float:
        elems = float(max(traffic.output_elements, 1))
        src = node.inputs[0].dtype if node.inputs else node.output_type
        dst = node.output_type

        complexity = 1.0

        if src != dst:
            complexity += 0.5

        if self.is_float_precision(src) != self.is_float_precision(dst):
            complexity += 1.0

        if self.precision_bit_width(src) != self.precision_bit_width(dst):
            complexity += 0.35

        if node.kind == OpKind.Rescale:
            complexity += 1.0
        if node.has_non_zero_zp:
            complexity += 0.5
        if node.is_per_channel_quantized:
            complexity += 0.35
        if node.rescale_scale32:
            complexity += 0.5
        if node.rescale_double_round:
            complexity += 0.35

        return elems * complexity

    def estimate_memory_movement_work(self, node: DAGNode, traffic: NodeTraffic) -> float:
        elems = float(max(traffic.output_elements, 1))

        if node.is_view_like and not node.is_layout_changing:
            return 0.0

        if node.kind in (OpKind.Transpose, OpKind.Gather, OpKind.Scatter, OpKind.Tile, OpKind.Reverse):
            return elems * 0.75

        if node.kind in (OpKind.Concat, OpKind.Pad):
            return elems * 0.35

        if node.kind == OpKind.Slice:
            return elems * 0.25

        if node.kind == OpKind.Reshape:
            return elems * 0.05

        return elems * 0.25

    def estimate_compute_work(self, node: DAGNode, traffic: NodeTraffic) -> float:
        # Prefer richer DAG metadata.
        work = 0.0

        if node.estimated_compute_ops > 0:
            work = max(work, float(node.estimated_compute_ops))

        if node.mac_count > 0:
            # For backward compatibility with older DAGs where estimated_compute_ops may just equal mac_count.
            work = max(work, float(2 * node.mac_count))

        if work > 0.0:
            return work

        # Fallbacks based on structural metadata.
        if node.kind == OpKind.MatMul and node.m and node.n and node.k:
            return float(2 * node.m * node.n * node.k)

        if node.kind in (OpKind.Conv2D, OpKind.Conv3D, OpKind.DepthwiseConv2D, OpKind.TransposeConv2D):
            kernel_mul = self._product(node.kernel_shape) if node.kernel_shape else 1
            input_channels = 1
            if node.inputs and node.inputs[0].shape:
                input_channels = max(1, int(node.inputs[0].shape[-1]))
            if node.is_depthwise:
                depth_factor = 1
            else:
                depth_factor = input_channels
            return float(max(node.output_elements, 1) * max(kernel_mul, 1) * max(depth_factor, 1) * 2)

        if node.category == OpCategory.Elementwise:
            return self.estimate_elementwise_work(node, traffic)

        if node.category == OpCategory.Cast:
            return self.estimate_cast_work(node, traffic)

        if node.category == OpCategory.MemoryMovement:
            return self.estimate_memory_movement_work(node, traffic)

        return float(max(traffic.output_elements, 1))

    # --------------------------------------------------------------------------
    # Efficiency / penalty helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def _remainder_for_tile(remainder_obj, tile: int) -> Optional[int]:
        if remainder_obj is None or tile <= 1:
            return None
        if tile == 8:
            return remainder_obj.mod8 if remainder_obj.mod8 >= 0 else None
        if tile == 16:
            return remainder_obj.mod16 if remainder_obj.mod16 >= 0 else None
        if tile == 32:
            return remainder_obj.mod32 if remainder_obj.mod32 >= 0 else None
        return None

    def _alignment_factor_for_dim(self, dim: Optional[int], remainder_obj, tile: int) -> float:
        if tile <= 1:
            return 1.0

        rem = self._remainder_for_tile(remainder_obj, tile)
        if rem is None:
            if dim is None:
                return 1.0
            rem = int(dim) % int(tile)

        if rem == 0:
            return 1.0

        frac = float(rem) / float(max(tile, 1))
        return max(0.72, 0.95 - 0.35 * frac)

    def alignment_efficiency_multiplier(
            self,
            node: DAGNode,
            profile: Optional[PerformanceProfile],
            traffic: NodeTraffic
    ) -> float:
        if not self.config.enable_alignment_penalties:
            return 1.0

        if profile is None:
            return 1.0

        # Matrix-alignment penalties.
        if profile.engine_type == EngineType.MATRIX and profile.native_matrix_shape is not None:
            shape = profile.native_matrix_shape
            factors = []

            # Matmul-like dims.
            factors.append(self._alignment_factor_for_dim(node.m, node.m_remainder, max(shape.m, 1)))
            factors.append(self._alignment_factor_for_dim(node.n, node.n_remainder, max(shape.n, 1)))
            factors.append(self._alignment_factor_for_dim(node.k, node.k_remainder, max(shape.k, 1)))

            # Convolution-like channel dims if lower-level GEMM dims are not present.
            out_tile = max(shape.m, shape.n, 1)
            factors.append(self._alignment_factor_for_dim(None, node.c_in_remainder, max(shape.k, 1)))
            factors.append(self._alignment_factor_for_dim(None, node.c_out_remainder, out_tile))

            product = 1.0
            useful = False
            for f in factors:
                if f < 1.0:
                    useful = True
                product *= f

            return max(0.45, product) if useful else 1.0

        # Small vectorization penalty for non-matrix paths.
        if profile.vector_width_elements is not None and profile.vector_width_elements > 1:
            elems = max(traffic.output_elements, 1)
            if elems % int(profile.vector_width_elements) != 0:
                if node.category == OpCategory.Elementwise:
                    return 0.97
                if node.category == OpCategory.Compute:
                    return 0.92

        return 1.0

    def op_efficiency_multiplier(
            self,
            node: DAGNode,
            profile: Optional[PerformanceProfile],
            traffic: NodeTraffic
    ) -> float:
        if not self.config.enable_kind_efficiency:
            return 1.0

        engine = profile.engine_type if profile is not None else EngineType.VECTOR

        if node.category == OpCategory.Compute:
            if node.kind == OpKind.MatMul:
                base = 0.93 if engine == EngineType.MATRIX else 0.72

            elif node.kind in (OpKind.Conv2D, OpKind.DepthwiseConv2D):
                if node.kind == OpKind.DepthwiseConv2D or node.is_depthwise:
                    base = 0.42 if engine == EngineType.MATRIX else 0.38
                elif node.is_pointwise_1x1:
                    base = 0.94 if engine == EngineType.MATRIX else 0.78
                else:
                    base = 0.85 if engine == EngineType.MATRIX else 0.63

            elif node.kind == OpKind.Conv3D:
                base = 0.68 if engine == EngineType.MATRIX else 0.55

            elif node.kind == OpKind.TransposeConv2D:
                base = 0.58 if engine == EngineType.MATRIX else 0.47

            elif node.kind in (OpKind.ReduceSum, OpKind.ReduceProduct, OpKind.ReduceMax, OpKind.ReduceMin):
                base = 0.50

            else:
                base = 0.70 if engine == EngineType.MATRIX else 0.60

            if node.has_non_zero_zp:
                base *= 0.97
            if node.is_per_channel_quantized:
                base *= 0.95

            return max(0.15, base)

        if node.category == OpCategory.Elementwise:
            if node.kind in (
                    OpKind.Exp, OpKind.Log, OpKind.Tanh, OpKind.Sigmoid,
                    OpKind.Rsqrt, OpKind.Reciprocal, OpKind.Table
            ):
                base = 0.35
            elif node.kind in (OpKind.ReduceSum, OpKind.ReduceProduct, OpKind.ReduceMax, OpKind.ReduceMin):
                base = 0.45
            elif node.kind == OpKind.Mul:
                base = 0.72
            else:
                base = 0.80

            if node.has_broadcast:
                base *= 0.95

            return max(0.15, base)

        if node.category == OpCategory.Cast:
            base = 0.60
            if node.kind == OpKind.Rescale:
                base = 0.45
            if node.has_non_zero_zp:
                base *= 0.92
            if node.rescale_scale32:
                base *= 0.92
            if node.rescale_double_round:
                base *= 0.95
            if node.is_per_channel_quantized:
                base *= 0.95
            return max(0.15, base)

        if node.category == OpCategory.MemoryMovement:
            if node.is_view_like and not node.is_layout_changing:
                return 1.0
            if node.kind in (OpKind.Transpose, OpKind.Gather, OpKind.Scatter, OpKind.Tile, OpKind.Reverse):
                return 0.25
            if node.kind in (OpKind.Concat, OpKind.Pad):
                return 0.35
            if node.kind == OpKind.Slice:
                return 0.45
            return 0.50

        return 1.0

    def memory_penalty_multiplier(self, node: DAGNode) -> float:
        if not self.config.enable_layout_penalties:
            return 1.0

        if node.is_view_like and not node.is_layout_changing:
            return 0.0

        mult = 1.0

        if node.kind in (OpKind.Transpose, OpKind.Gather, OpKind.Scatter, OpKind.Tile, OpKind.Reverse):
            mult *= 1.50
        elif node.kind in (OpKind.Concat, OpKind.Pad):
            mult *= 1.20
        elif node.kind == OpKind.Slice:
            mult *= 1.10

        if node.is_layout_changing:
            mult *= 1.15

        if node.has_broadcast and node.category == OpCategory.Elementwise:
            mult *= 1.05

        return mult

    def dispatch_overhead_multiplier(self, node: DAGNode, traffic: NodeTraffic) -> float:
        mult = 1.0

        if traffic.output_elements > 0:
            if traffic.output_elements <= 256:
                mult *= 1.25
            elif traffic.output_elements <= 4096:
                mult *= 1.10

        if node.is_view_like and not node.is_layout_changing:
            mult *= 0.50

        return mult

    def cast_penalty_multiplier(self, node: DAGNode) -> float:
        if not self.config.enable_cast_penalties or node.category != OpCategory.Cast:
            return 1.0

        mult = 1.15
        src = node.inputs[0].dtype if node.inputs else node.output_type
        dst = node.output_type

        if src != dst:
            mult *= 1.10

        if self.is_float_precision(src) != self.is_float_precision(dst):
            mult *= 1.10

        if node.kind == OpKind.Rescale:
            mult *= 1.10
        if node.has_non_zero_zp:
            mult *= 1.05
        if node.rescale_scale32:
            mult *= 1.05
        if node.rescale_double_round:
            mult *= 1.05

        return mult

    # --------------------------------------------------------------------------
    # Empirical overrides
    # --------------------------------------------------------------------------

    def unqualified_op_name(self, name: str) -> str:
        return name.split(".")[-1]

    def try_empirical_ops_per_ns(
            self,
            node: DAGNode,
            hw: HardwareProfile,
            memory_bin: MemoryBin
    ) -> Optional[float]:
        op_profiles = hw.empirical_op_profiles.operations

        candidates = [
            node.op_name,
            self.unqualified_op_name(node.op_name),
            node.kind.value if hasattr(node.kind, "value") else None,
        ]

        empirical = None
        for key in candidates:
            if key is None:
                continue
            empirical = op_profiles.get(key)
            if empirical is not None:
                break

        if empirical is None:
            return None

        lhs = node.inputs[0].dtype if node.inputs else node.output_type
        rhs = node.inputs[1].dtype if len(node.inputs) > 1 else lhs
        acc = node.accumulator_type if node.accumulator_type else node.output_type

        best = 0.0
        for comb in empirical.combinations:
            if comb.lhs_dtype != lhs or comb.rhs_dtype != rhs or comb.acc_dtype != acc:
                continue

            for size_bin in comb.size_bins:
                if size_bin.achieved_throughput_tops <= 0.0:
                    continue

                weight = 1.0
                if size_bin.memory_target == memory_bin:
                    weight *= 1.25
                if size_bin.is_native_multiple:
                    weight *= 1.05

                if size_bin.bound_state == BoundState.COMPUTE_BOUND:
                    weight *= 1.00
                elif size_bin.bound_state == BoundState.MEMORY_BANDWIDTH_BOUND:
                    weight *= 0.90
                elif size_bin.bound_state == BoundState.LATENCY_BOUND:
                    weight *= 0.75
                elif size_bin.bound_state == BoundState.UNSUPPORTED:
                    weight *= 0.20

                best = max(best, float(size_bin.achieved_throughput_tops) * 1000.0 * weight)

        return best if best > 0.0 else None

    # --------------------------------------------------------------------------
    # Main evaluator
    # --------------------------------------------------------------------------

    def evaluate_surrogate_latency_ns(self, dag: QuantizedDAG, hw: HardwareProfile) -> SurrogateEstimate:
        est = SurrogateEstimate(total_nodes=len(dag.nodes))
        if not dag.nodes:
            return est

        bandwidths = self.derive_bandwidths(hw)
        capacities = self.derive_cache_capacities(hw)

        if capacities.main_memory_bytes > 0:
            est.memory_pressure_ratio = float(dag.peak_activation_memory_bytes) / float(capacities.main_memory_bytes)
            est.exceeds_memory = dag.peak_activation_memory_bytes > int(float(capacities.main_memory_bytes) * 0.95)

        total_traffic_bytes = 0.0
        total_cast_traffic_bytes = 0.0
        unsupported_compute_nodes = 0

        for node in dag.nodes:
            traffic = self.derive_node_traffic(node)
            total_traffic_bytes += float(traffic.total_traffic_bytes)

            if node.category == OpCategory.Cast:
                est.cast_nodes += 1
                total_cast_traffic_bytes += float(traffic.total_traffic_bytes)

            memory_bin = self.classify_memory_bin(traffic.working_set_bytes, capacities)
            effective_bw = max(1.0, self.bandwidth_for_bin(bandwidths, memory_bin))

            # ------------------------------------------------------------------
            # Memory latency
            # ------------------------------------------------------------------
            mem_latency_ns = 0.0
            if self.config.enable_memory_latency:
                mem_latency_ns = float(traffic.total_traffic_bytes) / effective_bw
                mem_latency_ns *= self.memory_penalty_multiplier(node)

            # ------------------------------------------------------------------
            # Compute latency
            # ------------------------------------------------------------------
            compute_latency_ns = 0.0

            if self.config.enable_compute_latency:
                work_ops = self.estimate_compute_work(node, traffic)

                if node.category == OpCategory.Compute:
                    est.compute_nodes += 1

                    compute_prec = self.choose_compute_precision(node)
                    perf = self.best_compute_performance_for_precision(hw, compute_prec)

                    compute_support = self.classify_precision_support(hw, node, compute_prec, False)
                    acc_support = self.classify_precision_support(hw, node, node.accumulator_type, True) \
                        if node.accumulator_type else PrecisionSupportKind.Native

                    if compute_support == PrecisionSupportKind.Unsupported or \
                            acc_support == PrecisionSupportKind.Unsupported:
                        unsupported_compute_nodes += 1

                    ops_per_ns = perf.ops_per_ns

                    if self.config.enable_empirical_overrides:
                        empirical = self.try_empirical_ops_per_ns(node, hw, memory_bin)
                        if empirical is not None:
                            ops_per_ns = empirical
                        else:
                            ops_per_ns *= self.op_efficiency_multiplier(node, perf.profile, traffic)
                            ops_per_ns *= self.alignment_efficiency_multiplier(node, perf.profile, traffic)
                    else:
                        ops_per_ns *= self.op_efficiency_multiplier(node, perf.profile, traffic)
                        ops_per_ns *= self.alignment_efficiency_multiplier(node, perf.profile, traffic)

                    ops_per_ns = max(1.0, ops_per_ns)
                    compute_latency_ns = work_ops / ops_per_ns

                    if self.config.enable_support_penalties:
                        support_penalties = {
                            PrecisionSupportKind.Native: 1.0,
                            PrecisionSupportKind.Compatible: 1.10,
                            PrecisionSupportKind.Unknown: 1.75,
                            PrecisionSupportKind.Unsupported: 8.0,
                        }
                        compute_latency_ns *= support_penalties.get(compute_support, 1.0)
                        compute_latency_ns *= support_penalties.get(acc_support, 1.0)

                elif node.category == OpCategory.Elementwise:
                    compute_prec = self.choose_compute_precision(node)
                    ops_per_ns = self.best_vector_ops_per_ns_for_precision(hw, compute_prec)

                    if self.config.enable_empirical_overrides:
                        empirical = self.try_empirical_ops_per_ns(node, hw, memory_bin)
                        if empirical is not None:
                            ops_per_ns = empirical
                        else:
                            ops_per_ns *= self.op_efficiency_multiplier(node, None, traffic)
                    else:
                        ops_per_ns *= self.op_efficiency_multiplier(node, None, traffic)

                    ops_per_ns = max(1.0, ops_per_ns)
                    compute_latency_ns = work_ops / ops_per_ns

                    if self.config.enable_support_penalties and not self.has_execution_support(hw, compute_prec):
                        compute_latency_ns *= 4.0

                elif node.category == OpCategory.Cast:
                    ops_per_ns = self.best_vector_ops_per_ns_for_precision(hw, node.output_type)

                    if self.config.enable_empirical_overrides:
                        empirical = self.try_empirical_ops_per_ns(node, hw, memory_bin)
                        if empirical is not None:
                            ops_per_ns = empirical
                        else:
                            ops_per_ns *= self.op_efficiency_multiplier(node, None, traffic)
                    else:
                        ops_per_ns *= self.op_efficiency_multiplier(node, None, traffic)

                    ops_per_ns = max(1.0, ops_per_ns)
                    compute_latency_ns = work_ops / ops_per_ns

                    if self.config.enable_support_penalties and not self.has_storage_support(hw, node.output_type):
                        compute_latency_ns *= 3.0

                elif node.category == OpCategory.MemoryMovement:
                    ops_per_ns = self.best_vector_ops_per_ns_for_precision(hw, node.output_type)
                    ops_per_ns *= self.op_efficiency_multiplier(node, None, traffic)
                    ops_per_ns = max(1.0, ops_per_ns)
                    compute_latency_ns = work_ops / ops_per_ns

            # ------------------------------------------------------------------
            # Dispatch / fixed overhead
            # ------------------------------------------------------------------
            overhead = 0.0
            if self.config.enable_dispatch_overhead:
                overhead = self.default_dispatch_overhead_ns(hw.device_class, node.category)
                overhead *= self.dispatch_overhead_multiplier(node, traffic)

            node_latency_ns = max(mem_latency_ns, compute_latency_ns) + overhead

            if node.category == OpCategory.Cast:
                node_latency_ns *= self.cast_penalty_multiplier(node)

            if memory_bin == MemoryBin.DRAM_BOUND and hw.device_class == DeviceClass.GPU and \
                    node.category != OpCategory.Compute:
                node_latency_ns *= 1.10

            est.total_latency_ns += node_latency_ns

        if total_traffic_bytes > 0.0:
            est.cast_fraction = total_cast_traffic_bytes / total_traffic_bytes

        if est.compute_nodes > 0:
            est.unsupported_compute_fraction = float(unsupported_compute_nodes) / float(est.compute_nodes)

        return est
