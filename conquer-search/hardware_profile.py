import json
from enum import Enum
from dataclasses import dataclass, field, fields, is_dataclass
from typing import List, Dict, Optional, Any

from shared import Precision


class DeviceClass(str, Enum):
    CPU = "CPU"
    GPU = "GPU"
    NPU = "NPU"
    DSP = "DSP"


class EngineType(str, Enum):
    VECTOR = "vector"
    MATRIX = "matrix"
    SCALAR = "scalar"


class BoundState(str, Enum):
    COMPUTE_BOUND = "compute_bound"
    MEMORY_BANDWIDTH_BOUND = "memory_bandwidth_bound"
    LATENCY_BOUND = "latency_bound"
    UNSUPPORTED = "unsupported"


class MemoryBin(str, Enum):
    L1_RESIDENT = "L1_resident"
    L2_RESIDENT = "L2_resident"
    L3_RESIDENT = "L3_resident"
    DRAM_BOUND = "DRAM_bound"


@dataclass
class GlobalMemoryHierarchy:
    l3_cache_total_mb: float = 0.0
    l3_bandwidth_gbps: float = 0.0
    main_memory_gb: float = 0.0
    main_memory_bandwidth_gbps: float = 0.0


@dataclass
class NativeMatrixShape:
    m: int = 0
    n: int = 0
    k: int = 0


@dataclass
class PerformanceProfile:
    execution_support: bool = False
    storage_support: bool = False
    engine_type: EngineType = EngineType.SCALAR
    peak_tops: float = 0.0
    native_matrix_shape: Optional[NativeMatrixShape] = None
    vector_width_elements: Optional[int] = None


@dataclass
class ComputeCapabilities:
    performance_profiles: Dict[Precision, PerformanceProfile] = field(default_factory=dict)


@dataclass
class LocalMemory:
    registers_per_cu_kb: int = 0
    l1_cache_hardware_kb: int = 0
    l1_scratchpad_software_kb: int = 0
    l2_cache_shared_mb: float = 0.0


@dataclass
class ComputeDomain:
    domain_name: str = ""
    compute_units_count: int = 0
    simd_execution_width: int = 0
    local_memory: LocalMemory = field(default_factory=LocalMemory)
    compute_capabilities: ComputeCapabilities = field(default_factory=ComputeCapabilities)


@dataclass
class SizeBin:
    memory_target: MemoryBin = MemoryBin.DRAM_BOUND
    tensor_shape: List[int] = field(default_factory=list)
    is_native_multiple: bool = False
    speedup_vs_baseline: float = 1.0
    achieved_throughput_tops: float = 0.0
    bound_state: BoundState = BoundState.UNSUPPORTED


@dataclass
class OpCombination:
    lhs_dtype: Precision = Precision.FP32
    rhs_dtype: Precision = Precision.FP32
    acc_dtype: Precision = Precision.FP32
    size_bins: List[SizeBin] = field(default_factory=list)


@dataclass
class EmpiricalOp:
    combinations: List[OpCombination] = field(default_factory=list)


@dataclass
class EmpiricalOpProfiles:
    baseline_reference_dtype: Precision = Precision.FP32
    operations: Dict[str, EmpiricalOp] = field(default_factory=dict)


@dataclass
class HardwareProfile:
    device_id: str = ""
    vendor: str = ""
    architecture: str = ""
    device_class: DeviceClass = DeviceClass.CPU
    global_memory_hierarchy: GlobalMemoryHierarchy = field(default_factory=GlobalMemoryHierarchy)
    compute_domains: List[ComputeDomain] = field(default_factory=list)
    empirical_op_profiles: EmpiricalOpProfiles = field(default_factory=EmpiricalOpProfiles)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        gmh_data = data.get("global_memory_hierarchy", {}) or {}
        gmh = GlobalMemoryHierarchy(
            l3_cache_total_mb=_parse_float(gmh_data.get("l3_cache_total_mb", 0.0)),
            l3_bandwidth_gbps=_parse_float(gmh_data.get("l3_bandwidth_gbps", 0.0)),
            main_memory_gb=_parse_float(gmh_data.get("main_memory_gb", 0.0)),
            main_memory_bandwidth_gbps=_parse_float(gmh_data.get("main_memory_bandwidth_gbps", 0.0)),
        )

        cds: List[ComputeDomain] = []
        for cd_data in data.get("compute_domains", []) or []:
            lm_data = cd_data.get("local_memory", {}) or {}
            lm = LocalMemory(
                registers_per_cu_kb=_parse_int(lm_data.get("registers_per_cu_kb", 0)),
                l1_cache_hardware_kb=_parse_int(lm_data.get("l1_cache_hardware_kb", 0)),
                l1_scratchpad_software_kb=_parse_int(lm_data.get("l1_scratchpad_software_kb", 0)),
                l2_cache_shared_mb=_parse_float(lm_data.get("l2_cache_shared_mb", 0.0)),
            )

            perf_profiles: Dict[Precision, PerformanceProfile] = {}
            cc_data = (cd_data.get("compute_capabilities", {}) or {}).get("performance_profiles", {}) or {}
            for raw_prec, v in cc_data.items():
                if not isinstance(v, dict):
                    continue

                try:
                    prec = _parse_precision(raw_prec)
                except ValueError:
                    # Unknown precision key: skip it rather than crashing.
                    continue

                perf_profiles[prec] = PerformanceProfile(
                    execution_support=_parse_bool(v.get("execution_support", False)),
                    storage_support=_parse_bool(v.get("storage_support", False)),
                    engine_type=_parse_enum(EngineType, v.get("engine_type"), EngineType.SCALAR),
                    peak_tops=_parse_float(v.get("peak_tops", 0.0)),
                    native_matrix_shape=_parse_native_matrix_shape(v.get("native_matrix_shape")),
                    vector_width_elements=_parse_optional_int(v.get("vector_width_elements")),
                )

            cds.append(ComputeDomain(
                domain_name=str(cd_data.get("domain_name", "")),
                compute_units_count=_parse_int(cd_data.get("compute_units_count", 0)),
                simd_execution_width=_parse_int(cd_data.get("simd_execution_width", 0)),
                local_memory=lm,
                compute_capabilities=ComputeCapabilities(performance_profiles=perf_profiles),
            ))

        eop_data = data.get("empirical_op_profiles", {}) or {}
        ref_dtype = _parse_precision(
            eop_data.get("baseline_reference_dtype", "fp32"),
            default=Precision.FP32
        )

        operations: Dict[str, EmpiricalOp] = {}
        raw_ops = eop_data.get("operations", {}) or {}
        for op_name, op_data in raw_ops.items():
            if not isinstance(op_data, dict):
                operations[str(op_name)] = EmpiricalOp()
                continue

            combinations: List[OpCombination] = []
            for comb_data in op_data.get("combinations", []) or []:
                if not isinstance(comb_data, dict):
                    continue

                size_bins: List[SizeBin] = []
                for sb_data in comb_data.get("size_bins", []) or []:
                    if not isinstance(sb_data, dict):
                        continue

                    size_bins.append(SizeBin(
                        memory_target=_parse_enum(
                            MemoryBin,
                            sb_data.get("memory_target"),
                            MemoryBin.DRAM_BOUND
                        ),
                        tensor_shape=_parse_int_list(sb_data.get("tensor_shape", [])),
                        is_native_multiple=_parse_bool(sb_data.get("is_native_multiple", False)),
                        speedup_vs_baseline=_parse_float(sb_data.get("speedup_vs_baseline", 1.0)),
                        achieved_throughput_tops=_parse_float(sb_data.get("achieved_throughput_tops", 0.0)),
                        bound_state=_parse_enum(
                            BoundState,
                            sb_data.get("bound_state"),
                            BoundState.UNSUPPORTED
                        ),
                    ))

                combinations.append(OpCombination(
                    lhs_dtype=_parse_precision(comb_data.get("lhs_dtype", "fp32"), default=Precision.FP32),
                    rhs_dtype=_parse_precision(comb_data.get("rhs_dtype", "fp32"), default=Precision.FP32),
                    acc_dtype=_parse_precision(comb_data.get("acc_dtype", "fp32"), default=Precision.FP32),
                    size_bins=size_bins,
                ))

            operations[str(op_name)] = EmpiricalOp(combinations=combinations)

        try:
            dc = _parse_enum(DeviceClass, data.get("device_class", "CPU"), DeviceClass.CPU)
        except Exception:
            dc = DeviceClass.CPU

        return cls(
            device_id=str(data.get("device_id", "")),
            vendor=str(data.get("vendor", "")),
            architecture=str(data.get("architecture", "")),
            device_class=dc,
            global_memory_hierarchy=gmh,
            compute_domains=cds,
            empirical_op_profiles=EmpiricalOpProfiles(
                baseline_reference_dtype=ref_dtype,
                operations=operations,
            ),
        )

    @classmethod
    def from_json(cls, path: str) -> "HardwareProfile":
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_json_string(cls, s: str) -> "HardwareProfile":
        return cls.from_dict(json.loads(s))

    def to_dict(self) -> Dict[str, Any]:
        return _serialize_dataclass(self)

    def to_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=4)


# ------------------------------------------------------------------------------
# Parsing helpers
# ------------------------------------------------------------------------------

_PRECISION_ALIASES: Dict[str, str] = {
    # canonical floats
    "f32": "fp32",
    "float32": "fp32",
    "f16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "f64": "fp64",
    "float64": "fp64",
    "double": "fp64",

    # integers
    "i4": "int4",
    "s4": "int4",
    "i8": "int8",
    "s8": "int8",
    "qint8": "int8",
    "i16": "int16",
    "s16": "int16",
    "i32": "int32",
    "s32": "int32",

    # fp8 aliases
    "fp8e4m3": "fp8_e4m3",
    "f8e4m3": "fp8_e4m3",
    "e4m3": "fp8_e4m3",
    "fp8e5m2": "fp8_e5m2",
    "f8e5m2": "fp8_e5m2",
    "e5m2": "fp8_e5m2",
}


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _parse_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [_parse_int(v) for v in value]
    return [_parse_int(value)]


def _parse_enum(enum_cls, value: Any, default):
    if isinstance(value, enum_cls):
        return value
    if value is None:
        return default

    text = str(value).strip()

    # Exact constructor match first.
    try:
        return enum_cls(text)
    except Exception:
        pass

    upper = text.upper()
    if upper in enum_cls.__members__:
        return enum_cls[upper]

    lower = text.lower()
    for member in enum_cls:
        if str(member.value).lower() == lower:
            return member
        if member.name.lower() == lower:
            return member

    return default


def _parse_precision(value: Any, default: Optional[Precision] = None) -> Precision:
    if isinstance(value, Precision):
        return value

    if value is None:
        if default is not None:
            return default
        raise ValueError("Precision value is None")

    text = str(value).strip()
    canonical = _PRECISION_ALIASES.get(text.lower(), text)

    # Try case-insensitive match against enum values and names.
    for member in Precision:
        if str(member.value).lower() == canonical.lower():
            return member
        if member.name.lower() == canonical.lower():
            return member

    if default is not None:
        return default

    raise ValueError(f"Unknown precision value: {value}")


def _parse_native_matrix_shape(value: Any) -> Optional[NativeMatrixShape]:
    if value is None:
        return None
    if isinstance(value, NativeMatrixShape):
        return value

    if isinstance(value, dict):
        return NativeMatrixShape(
            m=_parse_int(value.get("m", 0)),
            n=_parse_int(value.get("n", 0)),
            k=_parse_int(value.get("k", 0)),
        )

    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return NativeMatrixShape(
            m=_parse_int(value[0]),
            n=_parse_int(value[1]),
            k=_parse_int(value[2]),
        )

    return None


# ------------------------------------------------------------------------------
# Serialization helpers
# ------------------------------------------------------------------------------

def _serialize_dataclass(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value

    if is_dataclass(obj):
        result = {}
        for f in fields(obj):
            value = getattr(obj, f.name)
            result[f.name] = _serialize_dataclass(value)
        return result

    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, Enum):
                key = str(k.value)
            else:
                key = str(k)
            out[key] = _serialize_dataclass(v)
        return out

    if isinstance(obj, (list, tuple)):
        return [_serialize_dataclass(v) for v in obj]

    return obj
