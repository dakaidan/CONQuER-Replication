from dataclasses import dataclass, field
from typing import List, Optional

from hardware_profile import Precision
from model_proxy import QuantizedDAG, DAGNode


# ------------------------------------------------------------------------------
# Ablation / configuration
# ------------------------------------------------------------------------------

@dataclass
class AccuracyModelConfig:
    """Toggleable features for surrogate accuracy estimation."""
    enable_activation_penalty: bool = True
    enable_weight_penalty: bool = True

    # Optional scaling factors if you want to weight activations vs weights differently
    activation_penalty_scale: float = 1.0
    weight_penalty_scale: float = 1.0


# ------------------------------------------------------------------------------
# Support structures
# ------------------------------------------------------------------------------

@dataclass
class NodeAccuracyPenalty:
    node_name: str
    layer_id: str
    activation_penalty: float = 0.0
    weight_penalty: float = 0.0
    total_penalty: float = 0.0


@dataclass
class SurrogateAccuracyEstimate:
    total_penalty: float = 0.0
    total_activation_penalty: float = 0.0
    total_weight_penalty: float = 0.0
    node_penalties: List[NodeAccuracyPenalty] = field(default_factory=list)


# ------------------------------------------------------------------------------
# Surrogate Accuracy Model
# ------------------------------------------------------------------------------

class SurrogateAccuracyModel:
    """
    Estimates the accuracy degradation (penalty) of a mixed-precision configuration.

    Uses a first-order Taylor approximation approach where:
    Damage = Sensitivity (Entropy) * Quantization Noise (2^-bits).
    """

    def __init__(self, config: Optional[AccuracyModelConfig] = None):
        self.config = config if config is not None else AccuracyModelConfig()

    @staticmethod
    def estimate_quantization_noise(precision: Optional[Precision]) -> float:
        """
        Estimates the relative amplitude of quantization noise introduced by a datatype.
        Calculated roughly as 2^(-bits), though FP formats are highly robust compared
        to integer formats of the same width due to dynamic range.
        """
        if precision is None:
            return 0.0

        if precision in (Precision.FP32, Precision.FP64):
            return 0.0

        if precision in (Precision.FP16, Precision.BF16):
            return 2.0 ** -11  # Negligible proxy noise for 16-bit floats

        if precision in (Precision.FP8_E4M3, Precision.FP8_E5M2):
            return 2.0 ** -7   # Slightly worse than INT8, but robust dynamic range

        if precision == Precision.INT8:
            return 2.0 ** -8   # Standard 8-bit noise

        if precision == Precision.INT4:
            return 2.0 ** -4   # High 4-bit noise

        if precision == Precision.INT16:
            return 2.0 ** -10

        if precision == Precision.INT32:
            return 0.0

        return 0.0

    def evaluate_surrogate_accuracy(self, dag: QuantizedDAG) -> SurrogateAccuracyEstimate:
        """
        Evaluates the entire DAG and returns an aggregated penalty score.
        A lower penalty indicates a configuration more likely to preserve original FP32 accuracy.
        """
        est = SurrogateAccuracyEstimate()

        for node in dag.nodes:
            node_pen = NodeAccuracyPenalty(
                node_name=node.op_name,
                layer_id=node.layer_id
            )

            # 1. Activation Penalty (Output of the layer)
            if self.config.enable_activation_penalty and node.activation_sensitivity is not None:
                act_noise = self.estimate_quantization_noise(node.output_type)

                # Damage = Fragility * Noise
                raw_act_penalty = node.activation_sensitivity * act_noise
                node_pen.activation_penalty = raw_act_penalty * self.config.activation_penalty_scale

            # 2. Weight Penalty (Inputs to the layer)
            if self.config.enable_weight_penalty and node.weight_sensitivity:
                # Extract only the constant inputs (weights/biases)
                constant_inputs = [inp for inp in node.inputs if inp.is_constant]

                # Zip the sensitivities with the constant operands
                for i, const_inp in enumerate(constant_inputs):
                    if i < len(node.weight_sensitivity):
                        w_noise = self.estimate_quantization_noise(const_inp.dtype)
                        w_sens = node.weight_sensitivity[i]

                        raw_w_penalty = w_sens * w_noise
                        node_pen.weight_penalty += (raw_w_penalty * self.config.weight_penalty_scale)

            # Aggregate
            node_pen.total_penalty = node_pen.activation_penalty + node_pen.weight_penalty

            est.total_activation_penalty += node_pen.activation_penalty
            est.total_weight_penalty += node_pen.weight_penalty
            est.total_penalty += node_pen.total_penalty

            est.node_penalties.append(node_pen)

        return est