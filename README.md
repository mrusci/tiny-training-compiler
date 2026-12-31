# Tiny Training Compiler for PULP On-Device Learning

This repository is a modified version of the original
[`mit-han-lab/tiny-training`](https://github.com/mit-han-lab/tiny-training)
repository, the codebase accompanying the paper
*[On-Device Training Under 256KB Memory](https://arxiv.org/abs/2206.15472)*
(Lin et al., NeurIPS 2022).

We build on the original Tiny Training Engine (TTE) framework to generate
forward and backward Relay graphs for PULP on-device learning deployment. The
main additions and modifications in this version are:

- PyTorch-to-ONNX export and conversion to forward/backward Relay graphs
  through `generate_training_graph.py` and
  `compilation/convert_onnx_relay_train.py`;
- memory-efficient backward operators in the Relay graphs (including the
  modified instance-normalization gradient);
- preparation of forward/backward Relay graphs for PULP on-device learning
  deployment.



## Getting started

### 1. Clone the repository and its submodules

```bash
git clone --recursive https://github.com/mrusci/tiny-training-compiler.git
cd tiny-training-compiler
```

If the repository was cloned without submodules, fetch them with:

```bash
git submodule update --init --recursive
```

### 2. Install TVM (required)

TVM is required by the compilation/autodiff flow. A TVM fork is included as the
Git submodule `third_party/tvm-hack` (URL:
`https://github.com/Lyken17/tvm-hack`). After initializing submodules, build
it following the TVM from-source instructions with LLVM enabled. The original
setup prerequisites are GCC/Clang, LLVM (< 14.0), and a Python version
compatible with that TVM build (see `compilation/README.md` and the
[TVM build documentation](https://tvm.apache.org/docs/install/from_source.html)
for details):

```bash
cd third_party/tvm-hack
mkdir -p build
cd build
cmake -DUSE_LLVM=ON ..
make -j"$(nproc)"
cd ../..
```

Then expose the TVM Python package to the build/export scripts:

```bash
export TVM_HOME="$PWD/third_party/tvm-hack"
export PYTHONPATH="$TVM_HOME/python:$PYTHONPATH"
```

If you use an existing TVM checkout instead, point `TVM_HOME` to it (or pass
`--tvm-home` to the generation script).

### 3. Install the Python requirements

Create/activate a Python environment and install PyTorch (required to load
checkpoints and export ONNX) together with ONNX and the TVM Python bindings:


### 4. Provide an input checkpoint

`generate_training_graph.py` expects a **PyTorch model checkpoint** saved with
`torch.save` and readable with `torch.load` (`.pth` file). PyTorch is therefore
required to read the input and perform the ONNX export. The `--model` option
selects the dummy input shape used for ONNX export:

```text
kws -> (1, 1, 49, 10)
vww -> (1, 3, 96, 96)
icl -> (1, 3, 32, 32)
```

You can pass any compatible checkpoint with `--checkpoint /path/to/model.pth`.

### 5. Example: KWS checkpoint from pytorch-benchmarks

For a concrete example, train or use the keyword-spotting model from
[`https://github.com/mrusci/pytorch-benchmarks.git`](https://github.com/mrusci/pytorch-benchmarks.git):

```bash
git clone https://github.com/mrusci/pytorch-benchmarks.git

cd pytorch-benchmarks/examples
python keyword_spotting_example.py \
  --log --log_dir kws_gn8_b100 --model_name ds_cnn_groupnorm
cd ../..
```

This produces the checkpoint
`pytorch-benchmarks/examples/builds/kws_gn8_b100/model_0.pth`. Generate its
forward/backward Relay graphs from the `tiny-training-compiler` directory:

```bash
python3 generate_training_graph.py \
  --model kws \
  --pytorch-benchmarks ../pytorch-benchmarks
```

Alternatively, specify the checkpoint explicitly:

```bash
python3 generate_training_graph.py \
  --model vww \
  --checkpoint /path/to/model.pth
```

Available options:

- `--model {kws,vww,icl}` — input-shape configuration to use (default: `icl`);
- `--checkpoint PATH` — path to the PyTorch `.pth` checkpoint;
- `--pytorch-benchmarks DIR` — optional directory used to locate the default
  checkpoint layout (`examples/builds/<model_dir>/model_0.pth`);
- `--tvm-home DIR` — path to the TVM checkout (default: `third_party/tvm-hack`
  or `TVM_HOME`);
- `--onnx-path PATH` — temporary ONNX file path;
- `--output-dir DIR` — directory where the Relay and parameter files are
  written (default: `test_backpro/`).

### 6. Generated files

The script writes the following files to `--output-dir` (default
`test_backpro/`):

```text
model_graph_fw.relay
model_graph_bw.relay
model_params_fw.txt
model_params_bw.txt
```

`model_params_fw.txt` and `model_params_bw.txt` contain the same parameters and
are identical; only one of them needs to be used.

## Original work and citation

The original Tiny Training Engine and QAS/sparse-update code were released by
MIT HAN Lab under the MIT license. If you use this code, please also cite the
original paper:

```bibtex
@inproceedings{lin2022ondevice,
  title     = {On-Device Training Under 256KB Memory},
  author    = {Lin, Ji and Zhu, Ligeng and Chen, Wei-Ming and Wang, Wei-Chen and Gan, Chuang and Han, Song},
  booktitle = {Annual Conference on Neural Information Processing Systems (NeurIPS)},
  year      = {2022}
}
```

See [LICENSE](LICENSE) for the license terms.

