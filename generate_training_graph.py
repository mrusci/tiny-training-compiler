#!/usr/bin/env python3
"""
    Generate forward/backward Relay graphs from a trained PyTorch checkpoint.
"""

import argparse
import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

# model name -> (checkpoint subdirectory under pytorch-benchmarks/examples/builds,
#                dummy input shape for ONNX export)
MODEL_CONFIGS = {
    "kws": ("kws_gn8_b100", (1, 1, 49, 10)),
    "vww": ("vww_gn8_b100", (1, 3, 96, 96)),
    "icl": ("imgcls_gn8_b100", (1, 3, 32, 32)),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a PyTorch model to ONNX and generate forward/backward Relay graphs."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS),
        default="icl",
        help="Benchmark model to export (default: icl)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to the PyTorch checkpoint (.pth). Defaults to "
        "<pytorch-benchmarks>/examples/builds/<model_dir>/model_0.pth",
    )
    parser.add_argument(
        "--pytorch-benchmarks",
        type=Path,
        default=Path(os.environ.get("PYT_BENCH", THIS_DIR.parent / "pytorch-benchmarks")),
        help="Path to the pytorch-benchmarks checkout (env: PYT_BENCH)",
    )
    parser.add_argument(
        "--tvm-home",
        type=Path,
        default=Path(os.environ.get("TVM_HOME", THIS_DIR / "third_party" / "tvm-hack")),
        help="Path to the TVM checkout (env: TVM_HOME)",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=THIS_DIR / "train_models" / "test" / "test.onnx",
        help="Temporary ONNX file to generate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=THIS_DIR / "test_backpro",
        help="Directory where forward/backward .relay and parameter files are written",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Respect TVM_HOME / PYT_BENCH when importing the compiler and checkpoint model.
    for path in (args.tvm_home / "python", args.pytorch_benchmarks, THIS_DIR):
        if path.is_dir():
            sys.path.insert(0, str(path))

    import torch
    from compilation.convert_onnx_relay_train import convert_onnx_to_relay_training_graph, mod_save

    model_dir, dummy_shape = MODEL_CONFIGS[args.model]
    if args.checkpoint is not None:
        model_path = args.checkpoint
    else:
        model_path = args.pytorch_benchmarks / "examples" / "builds" / model_dir / "model_0.pth"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}. "
            "Train the model with pytorch-benchmarks or pass --checkpoint."
        )

    args.onnx_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model:      {args.model}")
    print(f"Checkpoint: {model_path}")
    print(f"ONNX:       {args.onnx_path}")
    print(f"Output dir: {args.output_dir}")

    network = torch.load(str(model_path), map_location=torch.device("cpu"))
    print(network)

    dummy_input = torch.randn(*dummy_shape)
    torch.onnx.export(
        network,
        dummy_input,
        str(args.onnx_path),
        opset_version=10,
        export_params=True,
        do_constant_folding=False,
        training=torch.onnx.TrainingMode.TRAINING,
    )

    fwd_mod, bwd_mod, params = convert_onnx_to_relay_training_graph(str(args.onnx_path))

    mod_save(bwd_mod, params, str(args.output_dir), mode="bw")
    mod_save(fwd_mod, params, str(args.output_dir), mode="fw")
    print(f"Relay graphs and parameters saved to: {args.output_dir}")


if __name__ == "__main__":
    main()


