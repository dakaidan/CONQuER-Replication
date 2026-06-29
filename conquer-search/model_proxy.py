import json
import graphviz
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Any
from hardware_profile import Precision


class OpCategory(Enum):
    Compute = "Compute"
    MemoryMovement = "MemoryMovement"
    Elementwise = "Elementwise"
    Cast = "Cast"


class OpKind(Enum):
    Unknown = "unknown"

    MatMul = "matmul"
    Conv2D = "conv2d"
    Conv3D = "conv3d"
    DepthwiseConv2D = "depthwise_conv2d"
    TransposeConv2D = "transpose_conv2d"

    Cast = "cast"
    Rescale = "rescale"

    Transpose = "transpose"
    Reshape = "reshape"
    Slice = "slice"
    Concat = "concat"
    Pad = "pad"
    Gather = "gather"
    Scatter = "scatter"
    Tile = "tile"
    Reverse = "reverse"

    ReduceSum = "reduce_sum"
    ReduceProduct = "reduce_product"
    ReduceMax = "reduce_max"
    ReduceMin = "reduce_min"

    Add = "add"
    Sub = "sub"
    Mul = "mul"
    Maximum = "maximum"
    Minimum = "minimum"
    Clamp = "clamp"
    Exp = "exp"
    Log = "log"
    Tanh = "tanh"
    Sigmoid = "sigmoid"
    Rsqrt = "rsqrt"
    Reciprocal = "reciprocal"
    Table = "table"

    GenericElementwise = "generic_elementwise"


@dataclass
class AlignmentRemainders:
    mod8: int = -1
    mod16: int = -1
    mod32: int = -1


@dataclass
class OperandStats:
    dtype: Precision
    bytes: int
    is_constant: bool
    shape: List[int] = field(default_factory=list)
    num_elements: int = 0


@dataclass
class DAGNode:
    op_name: str
    layer_id: str
    category: OpCategory
    kind: OpKind

    inputs: List[OperandStats]

    accumulator_type: Optional[Precision]
    output_type: Precision

    output_shape: List[int]
    total_output_bytes: int
    output_elements: int

    mac_count: int
    estimated_compute_ops: int

    batch: Optional[int] = None
    m: Optional[int] = None
    n: Optional[int] = None
    k: Optional[int] = None

    kernel_shape: List[int] = field(default_factory=list)
    strides: List[int] = field(default_factory=list)
    dilations: List[int] = field(default_factory=list)
    pads: List[int] = field(default_factory=list)

    axis: Optional[int] = None
    permutation: List[int] = field(default_factory=list)
    reduce_axes: List[int] = field(default_factory=list)
    slice_start: List[int] = field(default_factory=list)
    slice_size: List[int] = field(default_factory=list)

    input_zero_point: Optional[int] = None
    weight_zero_point: Optional[int] = None
    output_zero_point: Optional[int] = None

    weight_sensitivity: List[float] = field(default_factory=list)
    activation_sensitivity: Optional[float] = None

    has_broadcast: bool = False
    is_view_like: bool = False
    is_layout_changing: bool = False
    is_per_channel_quantized: bool = False
    has_non_zero_zp: bool = False
    rescale_scale32: bool = False
    rescale_double_round: bool = False
    is_depthwise: bool = False
    is_pointwise_1x1: bool = False

    m_remainder: AlignmentRemainders = field(default_factory=AlignmentRemainders)
    n_remainder: AlignmentRemainders = field(default_factory=AlignmentRemainders)
    k_remainder: AlignmentRemainders = field(default_factory=AlignmentRemainders)
    c_in_remainder: AlignmentRemainders = field(default_factory=AlignmentRemainders)
    c_out_remainder: AlignmentRemainders = field(default_factory=AlignmentRemainders)

    parent_indices: List[int] = field(default_factory=list)
    child_indices: List[int] = field(default_factory=list)


@dataclass
class QuantizedDAG:
    nodes: List[DAGNode]
    total_model_parameters_bytes: int
    peak_activation_memory_bytes: int
    schema_version: int = 1

    @classmethod
    def from_json_string(cls, json_str: str) -> "QuantizedDAG":
        data = json.loads(json_str)
        nodes: List[DAGNode] = []

        for n in data.get("nodes", []):
            inputs = [
                OperandStats(
                    dtype=_parse_precision(i.get("dtype")),
                    bytes=int(i.get("bytes", 0)),
                    is_constant=bool(i.get("is_constant", False)),
                    shape=_parse_int_list(i.get("shape", [])),
                    num_elements=int(i.get("num_elements", 0)),
                )
                for i in n.get("inputs", [])
            ]

            acc_type_raw = n.get("accumulator_type")
            acc_type = _parse_precision(acc_type_raw) if acc_type_raw is not None else None

            nodes.append(DAGNode(
                op_name=n.get("op_name", ""),
                layer_id=n.get("layer_id", ""),
                category=_parse_enum(OpCategory, n.get("category"), OpCategory.Elementwise),
                kind=_parse_enum(OpKind, n.get("kind"), OpKind.Unknown),

                inputs=inputs,

                accumulator_type=acc_type,
                output_type=_parse_precision(n.get("output_type")),

                output_shape=_parse_int_list(n.get("output_shape", [])),
                total_output_bytes=int(n.get("total_output_bytes", 0)),
                output_elements=int(n.get("output_elements", 0)),

                mac_count=int(n.get("mac_count", 0)),
                estimated_compute_ops=int(n.get("estimated_compute_ops", n.get("mac_count", 0))),

                batch=_parse_optional_int(n.get("batch")),
                m=_parse_optional_int(n.get("m")),
                n=_parse_optional_int(n.get("n")),
                k=_parse_optional_int(n.get("k")),

                kernel_shape=_parse_int_list(n.get("kernel_shape", [])),
                strides=_parse_int_list(n.get("strides", [])),
                dilations=_parse_int_list(n.get("dilations", [])),
                pads=_parse_int_list(n.get("pads", [])),

                axis=_parse_optional_int(n.get("axis")),
                permutation=_parse_int_list(n.get("permutation", [])),
                reduce_axes=_parse_int_list(n.get("reduce_axes", [])),
                slice_start=_parse_int_list(n.get("slice_start", [])),
                slice_size=_parse_int_list(n.get("slice_size", [])),

                input_zero_point=_parse_optional_int(n.get("input_zero_point")),
                weight_zero_point=_parse_optional_int(n.get("weight_zero_point")),
                output_zero_point=_parse_optional_int(n.get("output_zero_point")),

                weight_sensitivity=_parse_float_list(n.get("weight_sensitivity", [])),
                activation_sensitivity=_parse_optional_float(n.get("activation_sensitivity")),

                has_broadcast=bool(n.get("has_broadcast", False)),
                is_view_like=bool(n.get("is_view_like", False)),
                is_layout_changing=bool(n.get("is_layout_changing", False)),
                is_per_channel_quantized=bool(n.get("is_per_channel_quantized", False)),
                has_non_zero_zp=bool(n.get("has_non_zero_zp", False)),
                rescale_scale32=bool(n.get("rescale_scale32", False)),
                rescale_double_round=bool(n.get("rescale_double_round", False)),
                is_depthwise=bool(n.get("is_depthwise", False)),
                is_pointwise_1x1=bool(n.get("is_pointwise_1x1", False)),

                m_remainder=_parse_alignment(n.get("m_remainder")),
                n_remainder=_parse_alignment(n.get("n_remainder")),
                k_remainder=_parse_alignment(n.get("k_remainder")),
                c_in_remainder=_parse_alignment(n.get("c_in_remainder")),
                c_out_remainder=_parse_alignment(n.get("c_out_remainder")),

                parent_indices=_parse_int_list(n.get("parent_indices", [])),
                child_indices=_parse_int_list(n.get("child_indices", [])),
            ))

        return cls(
            nodes=nodes,
            total_model_parameters_bytes=int(data.get("total_model_parameters_bytes", 0)),
            peak_activation_memory_bytes=int(data.get("peak_activation_memory_bytes", 0)),
            schema_version=int(data.get("schema_version", 1))
        )


def _parse_enum(enum_cls, value: Any, default):
    if isinstance(value, enum_cls):
        return value
    if value is None:
        return default

    text = str(value)

    try:
        return enum_cls(text)
    except Exception:
        pass

    if text in enum_cls.__members__:
        return enum_cls[text]

    upper = text.upper()
    if upper in enum_cls.__members__:
        return enum_cls[upper]

    lower = text.lower()
    for item in enum_cls:
        if str(item.value).lower() == lower:
            return item

    return default


def _parse_precision(value: Any) -> Precision:
    if isinstance(value, Precision):
        return value
    if value is None:
        return Precision.FP32

    text = str(value)

    # Try enum by raw value.
    for candidate in (text, text.upper(), text.lower()):
        try:
            return Precision(candidate)
        except Exception:
            pass

    # Try enum by member name.
    upper = text.upper()
    if upper in Precision.__members__:
        return Precision[upper]

    raise ValueError(f"Unknown precision value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _parse_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    return [int(v) for v in value]


def _parse_float_list(value: Any) -> List[float]:
    if value is None:
        return []
    return [float(v) for v in value]


def _parse_alignment(value: Any) -> AlignmentRemainders:
    if not isinstance(value, dict):
        return AlignmentRemainders()
    return AlignmentRemainders(
        mod8=int(value.get("mod8", -1)),
        mod16=int(value.get("mod16", -1)),
        mod32=int(value.get("mod32", -1)),
    )


def _get_color_for_precision(p: Precision) -> str:
    color_map = {
        Precision.FP32: "lightblue",
        Precision.FP16: "lightgreen",
        Precision.BF16: "palegreen",
        Precision.FP8_E4M3: "moccasin",
        Precision.FP8_E5M2: "peachpuff",
        Precision.INT32: "thistle",
        Precision.INT16: "plum",
        Precision.INT8: "lightsalmon",
        Precision.INT4: "lightcoral",
    }
    return color_map.get(p, "lightgrey")


def visualize_dag(dag: QuantizedDAG, output_path: str = "quantized_dag", view: bool = True):
    dot = graphviz.Digraph(comment='Quantized DAG')
    dot.attr(rankdir='TB', size='12,12')
    dot.attr('node', shape='box', style='filled,rounded', fontname='Helvetica')

    for i, node in enumerate(dag.nodes):
        color = _get_color_for_precision(node.output_type)
        label = f"<<B>{node.op_name}</B><BR/>"
        label += f"<FONT POINT-SIZE='10' COLOR='gray30'>{node.layer_id}</FONT><BR/>"
        label += f"<FONT POINT-SIZE='11'>Out: {node.output_type.value}</FONT>"
        if node.mac_count > 0:
            macs_str = f"{node.mac_count / 1e6:.2f}M" if node.mac_count > 1e6 else str(node.mac_count)
            label += f"<BR/><FONT POINT-SIZE='10' COLOR='purple'>MACs: {macs_str}</FONT>"
        label += ">"
        dot.node(str(i), label=label, fillcolor=color)

    for i, node in enumerate(dag.nodes):
        for child_idx in node.child_indices:
            dot.edge(str(i), str(child_idx))

    try:
        dot.render(output_path, format="pdf", view=view, cleanup=True)
        print(f"[*] Saved DAG visualization to {output_path}.pdf")
    except graphviz.backend.execute.ExecutableNotFound:
        print("[!] Graphviz executable not found. Please install 'graphviz'.")