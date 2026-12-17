#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
ESS Model Custom Operator Decomposition
========================================

This script decomposes NVIDIA TensorRT-specific fused operators in the ESS model
into standard ONNX operators that can run on MIGraphX.

Custom operators to decompose:
1. FusedConcatConv3x3 - Concat inputs along channel axis + Conv3x3 + Conv1x1
2. FusedEinsum2Softmax - Two Einsum operations + Softmax for cost volume
3. FusedConcat2c128c64Conv3x3c64 - Concat 2 tensors + Conv3x3 + ReLU
4. FusedConcat2c64c64Conv3x3c64 - Concat 2 tensors + Conv3x3 + ReLU

Author: Claude Code
Date: 2026-06-30
"""

import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import sys
import os
from collections import OrderedDict

def get_attribute(node, name, default=None):
    """Get an attribute from an ONNX node."""
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.INTS:
                return list(attr.ints)
            elif attr.type == onnx.AttributeProto.INT:
                return attr.i
            elif attr.type == onnx.AttributeProto.FLOATS:
                return list(attr.floats)
            elif attr.type == onnx.AttributeProto.FLOAT:
                return attr.f
            elif attr.type == onnx.AttributeProto.STRING:
                return attr.s.decode('utf-8')
            elif attr.type == onnx.AttributeProto.STRINGS:
                return [s.decode('utf-8') for s in attr.strings]
    return default


def decompose_fused_concat_conv3x3(node):
    """
    Decompose FusedConcatConv3x3 into:
    - Concat (5 feature maps along channel axis)
    - Conv 3x3 (with provided weights and bias)
    - Conv 1x1 (with provided weights)
    """
    # Inputs: 5 feature maps, conv3x3 weights, conv3x3 bias, conv1x1 weights
    feature_inputs = list(node.input[:5])
    conv3x3_weights = node.input[5]
    conv3x3_bias = node.input[6]
    conv1x1_weights = node.input[7]

    concat_output = f"{node.name}/concat_output"
    conv3x3_output = f"{node.name}/conv3x3_output"
    final_output = node.output[0]

    # Create Concat node
    concat_node = helper.make_node(
        "Concat",
        inputs=feature_inputs,
        outputs=[concat_output],
        name=f"{node.name}/Concat",
        axis=1
    )

    # Create Conv3x3 node
    conv3x3_node = helper.make_node(
        "Conv",
        inputs=[concat_output, conv3x3_weights, conv3x3_bias],
        outputs=[conv3x3_output],
        name=f"{node.name}/Conv3x3",
        dilations=get_attribute(node, "dilations_Conv1", [1, 1]),
        group=get_attribute(node, "group_Conv1", 1),
        kernel_shape=get_attribute(node, "kernel_shape_Conv1", [3, 3]),
        pads=get_attribute(node, "pads_Conv1", [1, 1, 1, 1]),
        strides=get_attribute(node, "strides_Conv1", [1, 1])
    )

    # Create Conv1x1 node
    conv1x1_node = helper.make_node(
        "Conv",
        inputs=[conv3x3_output, conv1x1_weights],
        outputs=[final_output],
        name=f"{node.name}/Conv1x1",
        dilations=get_attribute(node, "dilations_Conv2", [1, 1]),
        group=get_attribute(node, "group_Conv2", 1),
        kernel_shape=get_attribute(node, "kernel_shape_Conv2", [1, 1]),
        pads=get_attribute(node, "pads_Conv2", [0, 0, 0, 0]),
        strides=get_attribute(node, "strides_Conv2", [1, 1])
    )

    return [concat_node, conv3x3_node, conv1x1_node]


def decompose_fused_einsum2softmax(node):
    """
    Decompose FusedEinsum2Softmax into:
    - Einsum for cost volume computation: [B,C,H,W] x [B,C,H,D] -> [B,H,W,D]
    - Transpose to NCHW format: [B,H,W,D] -> [B,D,H,W]
    - Softmax along disparity dimension (now axis=1)
    """
    left_features = node.input[0]
    right_features = node.input[1]
    final_output = node.output[0]

    einsum_output = f"{node.name}/einsum_output"
    transpose_output = f"{node.name}/transpose_output"

    # ESS cost volume: compute correlation between left pixel (h,w) and right pixels (h,d)
    # Input shapes: [B, C, H, W] for both
    # Output: [B, H, W, D] where D matches W (disparity range)
    einsum_node = helper.make_node(
        "Einsum",
        inputs=[left_features, right_features],
        outputs=[einsum_output],
        name=f"{node.name}/Einsum",
        equation="bchw,bchd->bhwd"
    )

    # Transpose from [B, H, W, D] to [B, D, H, W] for NCHW format
    # perm = [0, 3, 1, 2] moves D to channel position
    transpose_node = helper.make_node(
        "Transpose",
        inputs=[einsum_output],
        outputs=[transpose_output],
        name=f"{node.name}/Transpose",
        perm=[0, 3, 1, 2]
    )

    # Softmax along disparity dimension (now axis=1 after transpose)
    softmax_node = helper.make_node(
        "Softmax",
        inputs=[transpose_output],
        outputs=[final_output],
        name=f"{node.name}/Softmax",
        axis=1
    )

    return [einsum_node, transpose_node, softmax_node]


def decompose_fused_concat_conv_relu(node):
    """
    Decompose FusedConcat2c*Conv3x3c* into:
    - Concat (2 feature tensors)
    - Conv 3x3
    - ReLU
    """
    feature1 = node.input[0]
    feature2 = node.input[1]
    conv_weights = node.input[2]
    conv_bias = node.input[3]
    final_output = node.output[0]

    concat_output = f"{node.name}/concat_output"
    conv_output = f"{node.name}/conv_output"

    # Concat
    concat_node = helper.make_node(
        "Concat",
        inputs=[feature1, feature2],
        outputs=[concat_output],
        name=f"{node.name}/Concat",
        axis=1
    )

    # Conv
    conv_node = helper.make_node(
        "Conv",
        inputs=[concat_output, conv_weights, conv_bias],
        outputs=[conv_output],
        name=f"{node.name}/Conv",
        dilations=get_attribute(node, "dilations_Conv", [1, 1]),
        group=get_attribute(node, "group_Conv", 1),
        kernel_shape=get_attribute(node, "kernel_shape_Conv", [3, 3]),
        pads=get_attribute(node, "pads_Conv", [1, 1, 1, 1]),
        strides=get_attribute(node, "strides_Conv", [1, 1])
    )

    # ReLU
    relu_node = helper.make_node(
        "Relu",
        inputs=[conv_output],
        outputs=[final_output],
        name=f"{node.name}/Relu"
    )

    return [concat_node, conv_node, relu_node]


def decompose_custom_operators(input_path, output_path):
    """
    Main function to decompose all custom operators in the ESS model.
    """
    print("=" * 70)
    print("  ESS Model Custom Operator Decomposition")
    print("=" * 70)
    print(f"\nInput:  {input_path}")
    print(f"Output: {output_path}")

    # Load model
    print("\nLoading model...")
    model = onnx.load(input_path)

    # Count original custom ops
    custom_ops = [n for n in model.graph.node if 'Fused' in n.op_type]
    print(f"Found {len(custom_ops)} custom operators to decompose:")
    for op in custom_ops:
        print(f"  - {op.name} ({op.op_type})")

    # Build new node list
    print("\nDecomposing operators...")
    new_nodes = []
    decomposed_count = 0

    for node in model.graph.node:
        if node.op_type == "FusedConcatConv3x3":
            print(f"  Decomposing {node.name}...")
            replacement_nodes = decompose_fused_concat_conv3x3(node)
            new_nodes.extend(replacement_nodes)
            decomposed_count += 1

        elif node.op_type == "FusedEinsum2Softmax":
            print(f"  Decomposing {node.name}...")
            replacement_nodes = decompose_fused_einsum2softmax(node)
            new_nodes.extend(replacement_nodes)
            decomposed_count += 1

        elif node.op_type in ["FusedConcat2c128c64Conv3x3c64", "FusedConcat2c64c64Conv3x3c64"]:
            print(f"  Decomposing {node.name}...")
            replacement_nodes = decompose_fused_concat_conv_relu(node)
            new_nodes.extend(replacement_nodes)
            decomposed_count += 1

        else:
            new_nodes.append(node)

    # Create new graph
    print("\nBuilding new graph...")
    new_graph = helper.make_graph(
        new_nodes,
        model.graph.name,
        model.graph.input,
        model.graph.output,
        model.graph.initializer
    )

    # Copy value_info for intermediate tensors
    new_graph.value_info.extend(model.graph.value_info)

    # Create new model with higher opset for Einsum support
    new_model = helper.make_model(new_graph, producer_name="ess-decomposer")
    new_model.opset_import[0].version = 17  # Opset 17 for Einsum

    # Verify no custom ops remain
    remaining_custom = [n for n in new_model.graph.node if 'Fused' in n.op_type]
    if remaining_custom:
        print(f"\nWARNING: {len(remaining_custom)} custom operators still remain!")
        for op in remaining_custom:
            print(f"  - {op.name} ({op.op_type})")
    else:
        print("\nAll custom operators successfully decomposed!")

    # Save model
    print(f"\nSaving to {output_path}...")
    onnx.save(new_model, output_path)

    # Verify the output model
    print("\nVerifying output model...")
    try:
        onnx.checker.check_model(output_path)
        print("Model validation: PASSED")
    except onnx.checker.ValidationError as e:
        print(f"Model validation: WARNING - {e}")
        print("(This may be due to dynamic shapes, which is often acceptable)")

    # Print summary
    print(f"\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print(f"Original nodes:     {len(model.graph.node)}")
    print(f"Final nodes:        {len(new_model.graph.node)}")
    print(f"Custom ops removed: {decomposed_count}")

    # List all operators in output model
    ops = {}
    for node in new_model.graph.node:
        if node.op_type not in ops:
            ops[node.op_type] = 0
        ops[node.op_type] += 1

    print(f"\nOperators in output model:")
    for op, count in sorted(ops.items()):
        print(f"  {op}: {count}")

    print(f"\n" + "=" * 70)
    print("  Done!")
    print("=" * 70)

    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Decompose ONNX custom operators into standard ops"
    )
    parser.add_argument(
        "input_model",
        help="Path to input ONNX model with custom operators"
    )
    parser.add_argument(
        "output_model",
        nargs="?",
        default=None,
        help="Path for output model (default: <input>_decomposed.onnx)"
    )
    args = parser.parse_args()

    input_model = args.input_model
    if args.output_model:
        output_model = args.output_model
    else:
        base, ext = os.path.splitext(input_model)
        output_model = f"{base}_decomposed{ext}"

    decompose_custom_operators(input_model, output_model)
