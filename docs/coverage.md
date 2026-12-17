# Coverage map

This file maps every section of the official API references to the topic that demonstrates it, or says why it is skipped or excluded. It was written before any topic code and is the contract for the rest of the project.

Checked on 2026-12-13 against the stable docs, each library's Sphinx object inventory (`objects.inv`), the installed packages, and the release notes of torch 2.12 to 2.15.

## How to read this file

- **Topic index** lists every topic with its ID, module and status (`planned` or `done`).
- **Part 1** has one row per section of the torch 2.15 "Reference API" sidebar (82 sections), with extra rows where a section has several parts.
- **Part 2** has one table per ecosystem library, one row per section of its API reference.
- The **Covered by** column holds topic IDs, `skipped` (the Note says why) or `excluded` (see the Excluded section for the replacement).
- A note such as "CUDA only" means the demo is written and runs where that hardware exists, and shows the reason and skips elsewhere.

### Stability labels

| Label | Meaning |
|---|---|
| stable | The docs page carries no beta, prototype, alpha or experimental banner |
| beta | The docs say "beta": the feature works, the API may still change |
| prototype | The docs say "prototype": may change or disappear without a deprecation cycle |
| alpha / experimental | The docs' own word, used by `torch.distributed` and a few others; treat like prototype |
| maintenance | Supported, bugs get fixed, no new features |

## Versions and sources

| Library | Pin | Status | API reference used | Documented objects |
|---|---|---|---|---|
| torch | 2.15.0 | Active | <https://docs.pytorch.org/docs/2.15/pytorch-api.html> | 4716 |
| torchvision | 0.29.2 | Active | <https://docs.pytorch.org/vision/stable/> (0.29) | 900 |
| torchaudio | 2.11.1 | **Maintenance phase** since 2.9 | <https://docs.pytorch.org/audio/stable/> (2.11) | 327 |
| torchcodec | 1.0.0 | Active | <https://meta-pytorch.org/torchcodec/stable/> (1.0) | 97 |
| torchdata | 0.11.0 | **Low activity**; last release Feb 2025 | <https://meta-pytorch.org/data/main/> | 36 |
| torchao | 0.18.0 | **New feature work minimized** (README) | <https://docs.pytorch.org/ao/stable/> (0.17; one release behind) | 111 |
| tensordict | 0.15.7 | Active | <https://docs.pytorch.org/tensordict/stable/> (0.15) | 197 |
| torchrl | 0.15.0 | Active | <https://docs.pytorch.org/rl/stable/> (0.15) | 1565 |
| torchrec | 1.10.0 | Active; Linux only (fbgemm-gpu) | <https://meta-pytorch.org/torchrec/> (docs say 1.0.0) | 31 |
| executorch | 1.6.0 | Active | <https://docs.pytorch.org/executorch/stable/> (1.5; one release behind) | 27 Python |
| captum | 0.9.0 | Active | <https://captum.ai/api/> (0.9.0) | 167 |
| opacus | 1.6.0 | Active | <https://opacus.ai/api/> (no inventory; pages read directly) | 34 pages |

"Documented objects" counts classes, functions and data in the inventory, without methods. Where the stable docs lag the pinned release (torchao, ExecuTorch) or document little (torchrec), rows marked "from the package" come from the installed package and its release notes.

The pins were installed together and one real call per library was run on the CPU builds: all passed.

## Topic index

IDs are stable. A topic's module is `src/torch_tour/<group>/tNN_<name>.py` and its notebook is `notebooks/<group>/NN_<name>.py`.

### Core (`core/`)

| ID | Title | Module | Needs | Status |
|---|---|---|---|---|
| core/01 | Tensor creation, dtypes and devices | `t01_tensor_creation` | | done |
| core/02 | Storage, views, strides and memory layout | `t02_memory_layout` | | done |
| core/03 | Indexing, joining and mutating | `t03_indexing` | | done |
| core/04 | Elementwise math, broadcasting and reductions | `t04_math_ops` | | done |
| core/05 | Linear algebra | `t05_linalg` | | done |
| core/06 | FFT, signal windows and special functions | `t06_spectral_special` | | done |
| core/07 | Random numbers and reproducibility | `t07_random` | | done |
| core/08 | Probability distributions | `t08_distributions` | | done |
| core/09 | Complex numbers | `t09_complex` | | done |
| core/10 | Sparse tensors | `t10_sparse` | | done |
| core/11 | Masked and nested tensors | `t11_masked_nested` | | done |
| core/12 | Foreach operations | `t12_foreach` | | done |
| core/13 | Serialization and interop | `t13_serialization` | | done |
| core/14 | Autograd mechanics and the graph | `t14_autograd` | | done |
| core/15 | Custom Function and gradient checking | `t15_custom_function` | | done |
| core/16 | Forward-mode AD and the functional API | `t16_forward_ad` | | done |
| core/17 | torch.func transforms | `t17_func` | | done |
| core/18 | Gradient checkpointing | `t18_checkpoint` | | done |
| core/19 | Module anatomy, containers and hooks | `t19_module` | | done |
| core/20 | Convolution, pooling and vision layers | `t20_conv_layers` | | done |
| core/21 | Activations, normalization, dropout and linear layers | `t21_activations_norms` | | done |
| core/22 | Recurrent layers, embeddings and sequences | `t22_recurrent` | | done |
| core/23 | Attention and transformers | `t23_attention` | | done |
| core/24 | Loss and distance functions | `t24_losses` | | done |
| core/25 | Initialization, parametrization and pruning | `t25_init_parametrize` | | done |
| core/26 | Optimizers | `t26_optimizers` | | done |
| core/27 | LR schedulers and weight averaging | `t27_schedulers` | | done |
| core/28 | Training loop, live curves and TensorBoard | `t28_training_loop` | | done |
| core/29 | CNN training: filters and feature maps | `t29_cnn` | | done |
| core/30 | Automatic mixed precision | `t30_amp` | | done |
| core/31 | Datasets and DataLoader | `t31_data` | | done |
| core/32 | torch.compile | `t32_compile` | C++ compiler for the inductor part | done |
| core/33 | torch.export | `t33_export` | | done |
| core/34 | Control flow operators and symbolic numbers | `t34_control_flow` | | done |
| core/35 | torch.fx | `t35_fx` | | done |
| core/36 | ONNX export | `t36_onnx` | `onnx` extra | done |
| core/37 | AOTInductor | `t37_aotinductor` | C++ compiler | done |
| core/38 | Custom operators and `__torch_function__` | `t38_custom_ops` | | done |
| core/39 | Profiler | `t39_profiler` | | done |
| core/40 | Benchmarking, threads and backends | `t40_benchmark_backends` | | done |
| core/41 | Accelerators and device memory | `t41_accelerators` | an accelerator for most demos | done |
| core/42 | Multiprocessing and futures | `t42_multiprocessing` | | done |
| core/43 | Distributed basics on gloo | `t43_distributed` | | done |
| core/44 | DistributedDataParallel | `t44_ddp` | | done |
| core/45 | DeviceMesh, DTensor and FSDP2 | `t45_dtensor_fsdp` | | done |
| core/46 | Pipelining and distributed checkpoint | `t46_pipelining_dcp` | | done |
| core/47 | RPC framework | `t47_rpc` | not on Windows | done |
| core/48 | Packaging and hub | `t48_package_hub` | download toggle for hub | done |
| core/49 | Testing, monitoring and logging | `t49_testing_logging` | | done |
| core/50 | C++ extensions | `t50_cpp_extension` | C++ compiler | done |

### Ecosystem (`ecosystem/<library>/`)

| ID | Title | Module | Needs | Status |
|---|---|---|---|---|
| tensordict/01 | TensorDict basics: batch size, keys, indexing | `t01_basics` | `tensordict` | done |
| tensordict/02 | tensorclass, TypedTensorDict and non-tensor data | `t02_tensorclass` | `tensordict` | done |
| tensordict/03 | Stacking, lazy stacks and variable-size data | `t03_stacking` | `tensordict` | done |
| tensordict/04 | Memory-mapped storage and import/export | `t04_storage` | `tensordict` | done |
| tensordict/05 | tensordict.nn modules and distributions | `t05_nn` | `tensordict` | done |
| tensordict/06 | Functional calls, vmap, compile and sharing between processes | `t06_interop` | `tensordict` | done |
| torchvision/01 | Transforms v2: geometry and color | `t01_transforms` | `vision` | done |
| torchvision/02 | Augmentation policies, CutMix and MixUp, custom transforms | `t02_augment` | `vision` | done |
| torchvision/03 | TVTensors: boxes, masks, keypoints and video | `t03_tv_tensors` | `vision` | done |
| torchvision/04 | Classification models and the weights API | `t04_models` | `vision`; download toggle | done |
| torchvision/05 | Detection, segmentation and keypoint models | `t05_detection_segmentation` | `vision`; download toggle | done |
| torchvision/06 | Video and optical-flow models | `t06_video_flow` | `vision`; download toggle | done |
| torchvision/07 | Operators: NMS, RoI, boxes, losses and layers | `t07_ops` | `vision` | done |
| torchvision/08 | Drawing and grid utilities | `t08_utils` | `vision` | done |
| torchvision/09 | Datasets | `t09_datasets` | `vision`; download toggle | done |
| torchvision/10 | Feature extraction | `t10_feature_extraction` | `vision` | done |
| torchcodec/01 | Video decoding | `t01_video_decoding` | `codec`, FFmpeg | done |
| torchcodec/02 | Audio decoding and encoding | `t02_audio` | `codec`, FFmpeg | done |
| torchcodec/03 | Video encoding, clip samplers and decoder transforms | `t03_encoding_samplers` | `codec`, FFmpeg | done |
| torchcodec/04 | Image decoding and encoding | `t04_images` | `codec` | done |
| torchcodec/05 | Demuxing and packet-level decoding | `t05_demuxing` | `codec`, FFmpeg | done |
| torchaudio/01 | Waveforms, I/O bridge and resampling | `t01_waveforms` | `audio` (`codec` for load/save) | done |
| torchaudio/02 | Spectral features | `t02_features` | `audio` | done |
| torchaudio/03 | Filters, effects and augmentation | `t03_filters_effects` | `audio` | done |
| torchaudio/04 | Models, losses and alignment | `t04_models` | `audio` | done |
| torchaudio/05 | Multi-channel processing and metrics | `t05_multichannel` | `audio` | done |
| torchaudio/06 | Pipelines and datasets | `t06_pipelines_datasets` | `audio`; download toggle | done |
| torchdata/01 | torchdata.nodes | `t01_nodes` | `data` | done |
| torchdata/02 | StatefulDataLoader | `t02_stateful_dataloader` | `data` | done |
| torchao/01 | Post-training quantization with `quantize_` | `t01_quantize` | `ao` | done |
| torchao/02 | Quantization-aware training | `t02_qat` | `ao` | done |
| torchao/03 | Sparsity | `t03_sparsity` | `ao` | done |
| torchao/04 | PT2E graph quantization | `t04_pt2e` | `ao` | done |
| torchao/05 | Float8 training | `t05_float8` | `ao`; recent CUDA GPU for the speed-up | done |
| torchao/06 | Prototype features | `t06_prototype` | `ao` | done |
| executorch/01 | Export, edge dialect and the `.pte` file | `t01_export` | `executorch` | done |
| executorch/02 | Backends and delegation | `t02_backends` | `executorch` | done |
| executorch/03 | Python runtime | `t03_runtime` | `executorch` | done |
| executorch/04 | Quantization for edge devices | `t04_quantization` | `executorch`, `ao` | done |
| executorch/05 | Developer tools | `t05_devtools` | `executorch` | done |
| captum/01 | Gradient-based attribution | `t01_gradient_attribution` | `captum` | done |
| captum/02 | Perturbation-based attribution | `t02_perturbation` | `captum` | done |
| captum/03 | NoiseTunnel, baselines and visualization | `t03_noise_visualization` | `captum` | done |
| captum/04 | Layer and neuron attribution | `t04_layer_neuron` | `captum` | done |
| captum/05 | Metrics and robustness | `t05_metrics_robustness` | `captum` | done |
| captum/06 | Concepts and influential examples | `t06_concept_influence` | `captum` | done |
| captum/07 | LLM attribution and stochastic gates | `t07_llm_gates` | `captum` | done |
| opacus/01 | DP-SGD with PrivacyEngine | `t01_privacy_engine` | `opacus` | done |
| opacus/02 | Per-sample gradients | `t02_grad_samples` | `opacus` | done |
| opacus/03 | Privacy accounting and schedulers | `t03_accounting` | `opacus` | done |
| opacus/04 | Validation, DP layers and memory | `t04_validation_layers` | `opacus` | done |
| opacus/05 | Fast gradient clipping and distributed DP | `t05_fast_clipping` | `opacus` | done |
| torchrl/01 | Specs and environments | `t01_envs_specs` | `rl` | done |
| torchrl/02 | Transforms and batched environments | `t02_transforms` | `rl` | done |
| torchrl/03 | Modules: actors, values, distributions, exploration | `t03_modules` | `rl` | done |
| torchrl/04 | Collectors | `t04_collectors` | `rl` | done |
| torchrl/05 | Replay buffers | `t05_replay_buffers` | `rl` | done |
| torchrl/06 | Objectives and value estimators | `t06_objectives` | `rl` | done |
| torchrl/07 | PPO from start to finish | `t07_ppo` | `rl` | done |
| torchrl/08 | DQN and SAC from start to finish | `t08_dqn_sac` | `rl` | done |
| torchrl/09 | Trainers, loggers, recorders and checkpoints | `t09_trainers_logging` | `rl` | done |
| torchrl/10 | Multi-agent, planning and model-based tools | `t10_multiagent_planning` | `rl` | done |
| torchrec/01 | Sparse data structures | `t01_sparse` | `rec` (Linux) | done |
| torchrec/02 | Embedding modules | `t02_embeddings` | `rec` (Linux) | done |
| torchrec/03 | Models and training | `t03_models` | `rec` (Linux) | done |
| torchrec/04 | Metrics | `t04_metrics` | `rec` (Linux) | done |
| torchrec/05 | Sharding, distributed training and inference | `t05_distributed` | `rec` (Linux) | done |

---

# Part 1: Core (`torch` 2.15)

Rows follow the order of the Reference API sidebar.

## torch (top-level namespace)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch › Tensors | `is_tensor`, `numel`, `set_default_dtype`, `set_printoptions`, `set_default_device` | stable | core/01 | |
| torch › Creation Ops | `tensor`, `as_tensor`, `zeros`, `arange`, `linspace`, `eye`, `full`, `*_like`, `from_numpy`, `frombuffer`, `complex`, `polar` | stable | core/01 | |
| torch › Indexing, Slicing, Joining, Mutating Ops | `cat`, `stack`, `split`, `gather`, `scatter*`, `index_*`, `where`, `take_along_dim`, `permute`, `squeeze` | stable | core/03 | |
| torch › Accelerators | `torch.Stream`, `torch.Event` | stable | core/41 | Accelerator only |
| torch › Generators | `torch.Generator` | stable | core/07 | |
| torch › Random sampling | `manual_seed`, `rand*`, `normal`, `multinomial`, `bernoulli`, in-place samplers | stable | core/07 | |
| torch › Quasi-random sampling | `quasirandom.SobolEngine` | stable | core/07 | |
| torch › Serialization | `save`, `load` | stable | core/13 | |
| torch › Parallelism | `get_num_threads`, `set_num_threads`, interop threads | stable | core/40 | |
| torch › Locally disabling gradient computation | `no_grad`, `enable_grad`, `set_grad_enabled`, `inference_mode` | stable | core/14 | |
| torch › Math › Constants | `inf`, `nan`, `pi`, `e`, `newaxis` | stable | core/04 | |
| torch › Math › Pointwise Ops | `abs` … `xlogy`, bitwise ops, `clamp`, `lerp` | stable | core/04 | |
| torch › Math › Reduction Ops | `sum`, `mean`, `std`, `amax`, `argmax`, `logsumexp`, `quantile`, `unique` | stable | core/04 | |
| torch › Math › Comparison Ops | `eq`, `isclose`, `isfinite`, `sort`, `topk`, `kthvalue`, `argsort` | stable | core/04 | |
| torch › Math › Spectral Ops | `stft`, `istft`, window functions | stable | core/06 | |
| torch › Math › Other Operations | `einsum`, `cumsum`, `diff`, `bincount`, `histc`, `cdist`, `tril`, `flip`, `roll`, `searchsorted`, `meshgrid` | stable | core/04 | |
| torch › Math › BLAS and LAPACK Operations | `matmul`, `bmm`, `addmm`, `baddbmm`, `outer`, `dot`, `chain_matmul` | stable | core/05 | `torch.cholesky` and `torch.qr` were removed in 2.14 |
| torch › Math › Foreach Operations | pointer to `torch.foreach` | beta | core/12 | |
| torch › Utilities | `result_type`, `can_cast`, `promote_types`, `use_deterministic_algorithms`, `set_float32_matmul_precision`, `get_device_module`, autocast state queries | stable | core/01, core/07 | TorchScript helpers listed here (`import_ir_module`, `parse_ir`) are excluded |
| torch › Type Information | `torch.TensorType` | stable | core/01 | |
| torch › Symbolic Numbers | `SymInt`, `SymFloat`, `SymBool`, `sym_*` | stable | core/34 | |
| torch › Export Path | pointer to `torch.export` | prototype (banner on this section) | core/33 | |
| torch › Control Flow | `torch.cond` | prototype | core/34 | `torch.while_loop` exists in the package but is not in this docs section; shown and labeled undocumented |
| torch › Optimizations | `torch.compile` | stable | core/32 | |
| torch › Operator Tags | `torch.Tag` | stable | core/38 | |

## torch.nn

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Aliases in torch.nn | `torch.nn.modules.*` aliases of the public names | stable | core/19 | Shown as a fact, not a separate demo |
| torch.nn › Parameter types | `Parameter`, `Buffer`, `UninitializedParameter`, `UninitializedBuffer` | stable | core/19 | |
| torch.nn › Containers | `Module`, `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`, global hooks | stable | core/19 | |
| torch.nn › Convolution Layers | `Conv1d/2d/3d`, transposed and lazy variants, `Unfold`, `Fold` | stable | core/20, core/29 | core/29 trains a small CNN and shows its learned filters and feature maps |
| torch.nn › Pooling layers | max, average, LP, fractional, adaptive pooling, `MaxUnpool2d` | stable | core/20 | |
| torch.nn › Padding Layers | reflection, replication, zero, constant, circular padding | stable | core/20 | |
| torch.nn › Non-linear Activations (weighted sum, nonlinearity) | `ReLU`, `GELU`, `SiLU`, `Mish`, `Tanh`, `Hardswish`, `PReLU`, `MultiheadAttention` | stable | core/21, core/23 | `MultiheadAttention` is in core/23 |
| torch.nn › Non-linear Activations (other) | `Softmax`, `LogSoftmax`, `Softmin`, `Softmax2d`, `AdaptiveLogSoftmaxWithLoss` | stable | core/21 | |
| torch.nn › Normalization Layers | `BatchNorm*`, `GroupNorm`, `LayerNorm`, `InstanceNorm*`, `RMSNorm`, `LocalResponseNorm`, `SyncBatchNorm` | stable | core/21 | `SyncBatchNorm` is exercised in core/44 |
| torch.nn › Recurrent Layers | `RNN`, `LSTM`, `GRU` and their cells | stable | core/22 | |
| torch.nn › Transformer Layers | `Transformer`, encoder and decoder layers and stacks | stable | core/23 | |
| torch.nn › Linear Layers | `Identity`, `Linear`, `Bilinear`, `LazyLinear` | stable | core/21 | |
| torch.nn › Dropout Layers | `Dropout`, `Dropout1d/2d/3d`, `AlphaDropout`, `FeatureAlphaDropout` | stable | core/21 | |
| torch.nn › Sparse Layers | `Embedding`, `EmbeddingBag` | stable | core/22 | |
| torch.nn › Distance Functions | `CosineSimilarity`, `PairwiseDistance` | stable | core/24 | |
| torch.nn › Loss Functions | all 23 losses, including `LinearCrossEntropyLoss` (new in 2.13) | stable | core/24 | |
| torch.nn › Vision Layers | `PixelShuffle`, `PixelUnshuffle`, `Upsample`, `UpsamplingNearest2d`, `UpsamplingBilinear2d` | stable | core/20 | |
| torch.nn › Shuffle Layers | `ChannelShuffle` | stable | core/20 | |
| torch.nn › DataParallel Layers › `nn.DataParallel` | single-process multi-GPU wrapper | stable | skipped | Needs two or more GPUs; the docs recommend DistributedDataParallel instead |
| torch.nn › DataParallel Layers › `DistributedDataParallel` | multi-process data parallelism | stable | core/44 | Runs on CPU processes with gloo |
| torch.nn › Utilities | gradient clipping, `parametrize`, `parametrizations`, `prune`, `fuse_*`, `skip_init`, `stateless.functional_call`, memory-format converters, `Flatten`, `Unflatten` | stable | core/25 | |
| torch.nn › Utilities › `nn.utils.rnn` | `pack_padded_sequence`, `pad_sequence`, `PackedSequence` | stable | core/22 | |
| torch.nn › Quantized Functions | pointer to the quantization docs | legacy | excluded | See Excluded: quantization |
| torch.nn › Lazy Modules Initialization | `LazyModuleMixin` | stable | core/19 | |
| torch.nn.functional › Convolution and Pooling functions | `conv*`, `unfold`, `fold`, `*_pool*` | stable | core/20 | |
| torch.nn.functional › Attention Mechanisms | `scaled_dot_product_attention` | beta | core/23 | The function's docstring says beta; the docs page carries no banner |
| torch.nn.functional › Non-linear activation, Linear, Dropout functions | functional forms of the layers | stable | core/21 | |
| torch.nn.functional › Sparse functions | `embedding`, `embedding_bag`, `one_hot` | stable | core/22 | |
| torch.nn.functional › Distance and Loss functions | functional forms, `ctc_loss`, `triplet_margin_loss` | stable | core/24 | |
| torch.nn.functional › Vision functions | `interpolate`, `grid_sample`, `affine_grid`, `pixel_shuffle`, `pad` | stable | core/20 | |
| torch.nn.functional › DataParallel functions | `data_parallel` | stable | skipped | Needs two or more GPUs |
| torch.nn.functional › Low-Precision functions | `grouped_mm`, `ScalingType`, `SwizzleType` | stable | core/21 | Shown where the device supports it; otherwise the reason is shown |
| torch.nn.init | `xavier_*`, `kaiming_*`, `orthogonal_`, `trunc_normal_`, `calculate_gain` | stable | core/25 | |
| torch.nn.attention | `sdpa_kernel`, `SDPBackend`, flash-attention implementation registry, `bias`, `flex_attention` | beta; `bias` and `flex_attention` prototype | core/23 | Labels from the docstrings and the flex_attention banner; compiled `flex_attention` needs a C++ compiler; `varlen` attention needs CUDA |

## Tensor

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.Tensor | the class, data types, initializing and cloning, 526 methods | stable | core/01, core/02, core/03, core/04 | Methods are shown through the function they mirror |
| Tensor Attributes | `torch.dtype`, `torch.device`, `torch.layout`, `torch.memory_format` | stable | core/01, core/02 | |
| Tensor Views | view semantics and the list of view ops | stable | core/02 | |
| torch.Size | `torch.Size` | stable | core/01 | |
| torch.Storage | `UntypedStorage`, typed storages | stable | core/02 | Typed storage classes are legacy; only `UntypedStorage` is demonstrated |
| Type Info | `torch.finfo`, `torch.iinfo` | stable | core/01 | |
| Meta device | `device="meta"` tensors | stable | core/01 | |
| Complex Numbers | complex dtypes, `view_as_real`, autograd on complex | stable | core/09 | |
| torch.random | `fork_rng`, `get_rng_state`, `set_rng_state`, `thread_safe_generator` | stable | core/07 | |
| torch.sparse | COO, CSR, CSC, BSR, BSC, sparse ops | beta | core/10 | |
| torch.sparse › Sparse Semi-Structured Tensors | 2:4 sparsity with cuSPARSELt | prototype | core/10 | CUDA only |
| torch.masked | `MaskedTensor`, masked reductions | prototype | core/11 | |
| torch.nested | `nested_tensor`, jagged layout | prototype | core/11 | Docs: "not currently under active development" |
| torch.foreach | 90 list-of-tensor ops | beta | core/12 | New public module in 2.15 |

## Math libraries

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.linalg | properties, decompositions, solvers, inverses, matrix functions, products, tensor ops | stable | core/05 | |
| torch.linalg › Experimental Functions | `cholesky_ex`, `inv_ex`, `solve_ex`, `lu_factor_ex`, `ldl_factor` | experimental | core/05 | |
| torch.fft | `fft`, `rfft`, `fft2`, `fftn`, `fftfreq`, `fftshift`, Hermitian variants | stable | core/06 | |
| torch.signal | `signal.windows` (11 windows) | stable | core/06 | |
| torch.special | Bessel, gamma, error and zeta functions, `logit`, `expit`, `xlog1py` | stable | core/06 | |
| torch.distributions | distributions, `kl`, `transforms`, `constraints`, `constraint_registry` | stable | core/08 | |

## Autograd

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.autograd › `backward`, `grad` | reverse-mode entry points | stable | core/14 | |
| torch.autograd › Forward-mode Automatic Differentiation | `forward_ad.dual_level`, `make_dual`, `unpack_dual` | beta | core/16 | |
| torch.autograd › Functional higher level API | `functional.jacobian`, `hessian`, `vjp`, `jvp`, `hvp`, `vhp` | stable | core/16 | The docs point new code to `torch.func`; both are shown side by side |
| torch.autograd › Locally disabling gradient computation | grad modes compared | stable | core/14 | |
| torch.autograd › Default gradient layouts | `.grad` layout, `zero_grad(set_to_none=...)` | stable | core/14 | |
| torch.autograd › In-place operations on Tensors | version counters, correctness checks | stable | core/14 | |
| torch.autograd › Variable (deprecated) | `Variable` | deprecated | excluded | |
| torch.autograd › Tensor autograd functions | `requires_grad`, `is_leaf`, `retain_grad`, `register_hook`, `detach` | stable | core/14 | |
| torch.autograd › Function, context mixins, custom Function utilities | `Function`, `save_for_backward`, `mark_non_differentiable`, `once_differentiable`, `BackwardCFunction` | stable | core/15 | |
| torch.autograd › Numerical gradient checking | `gradcheck`, `gradgradcheck`, `GradcheckError` | stable | core/15 | |
| torch.autograd › Profiler | `autograd.profiler.profile`, `emit_nvtx`, `emit_itt` | legacy | excluded | Use `torch.profiler` (core/39) |
| torch.autograd › Debugging and anomaly detection | `detect_anomaly`, `set_detect_anomaly`, `grad_mode.set_multithreading_enabled` | stable | core/14 | |
| torch.autograd › Autograd graph | `graph.Node`, hooks, `saved_tensors_hooks`, `save_on_cpu`, `GradientEdge`, `increment_version` | stable | core/14 | |
| torch.func | `grad`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp`, `jvp`, `linearize`, `functional_call`, `stack_module_state`, `functionalize` | beta | core/17 | |
| torch.utils.checkpoint | `checkpoint`, `checkpoint_sequential`, selective checkpointing contexts | stable | core/18 | `use_reentrant` must be passed explicitly |

## Training

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.optim › How to use, Base class, Algorithms | `Optimizer` and 15 algorithms, including `Adafactor` and `Muon` | stable | core/26 | |
| torch.optim › Functional optimizer API | `torch.optim.functional.*` | stable | core/26 | New public module in 2.15 |
| torch.optim › Optimizer step hooks, Utilities | step and state-dict hooks, `swap_in_optimizer_params_and_state` | stable | core/26 | |
| torch.optim › How to adjust learning rate | 15 schedulers in `lr_scheduler` | stable | core/27 | |
| torch.optim › Named parameters and state dicts | loading optimizer state by parameter name | stable | core/27 | |
| torch.optim › Weight Averaging (SWA and EMA) | `swa_utils.AveragedModel`, `SWALR`, `update_bn` | stable | core/27 | |
| torch.amp › Autocasting, Gradient Scaling | `autocast`, `GradScaler`, `custom_fwd`, `custom_bwd`, `is_autocast_available` | stable | core/30 | CPU bfloat16 runs anywhere; GradScaler needs an accelerator |
| torch.amp › Autocast Op Reference | per-device op eligibility (CUDA, XPU, CPU) | stable; XPU part experimental | core/30 | |
| torch.utils.data | `Dataset`, `IterableDataset`, `DataLoader`, samplers, `random_split`, collate, workers, memory pinning | stable | core/31 | |
| torch.utils.tensorboard | `SummaryWriter` and its `add_*` methods | stable | core/28 | Also used by every training topic |
| torch.utils.deterministic | `fill_uninitialized_memory` | stable | core/07 | |
| torch.utils.module_tracker | `ModuleTracker` | stable | core/19 | |
| torch.__future__ | module-conversion flags | stable | core/19 | |

## Compiler stack

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.compiler | `compile`, `list_backends`, `disable`, `set_stance`, `is_compiling`, `allow_in_graph`, `substitute_in_graph`, guard controls, cache artifacts, `nested_compile_region` | stable | core/32 | Capture and guards run with `backend="eager"`; the inductor backend needs a C++ compiler |
| torch.compiler › torch.compiler.precompile | ahead-of-time precompilation | prototype | core/32 | Guarded |
| torch._logging | `set_logs`, components and artifacts | beta | core/32, core/49 | |
| torch.export | `export`, `Dim`, `ShapesCollection`, `AdditionalInputs`, `ExportedProgram`, `run_decompositions`, `save`, `load`, `unflatten`, `draft_export` | stable | core/33 | The page lost its prototype banner in the 2.9 docs; the pointer on the torch page still says prototype |
| torch.fx | `symbolic_trace`, `Graph`, `Node`, `GraphModule`, `Interpreter`, `Transformer`, `replace_pattern`, `wrap` | stable | core/35 | |
| torch.fx › passes and helper modules | `subgraph_rewriter`, `passes.*`, `operator_schemas`, `traceback` | stable | core/35 | Representative passes only: shape propagation, splitting, graph drawing |
| torch.fx.experimental › `symbolic_shapes`, `proxy_tensor`, `sym_node` | `ShapeEnv`, `make_fx`, guards on symbolic shapes | experimental | core/35 | |
| torch.fx.experimental › other modules | `unification.*`, `migrate_gradual_types.*`, `accelerator_partitioner`, `merge_matmul`, `meta_tracer`, `validator` | experimental | skipped | Internal research modules with no usage docs; `validator` also needs z3 |
| torch.onnx | `export(dynamo=True)`, `ONNXProgram`, `ExportableModule`, `InputObserver`, `ops` | stable | core/36 | Needs the `onnx` extra; checked against onnxruntime |
| torch.onnx › Deprecated APIs | TorchScript-based exporter (`dynamo=False`) | deprecated | excluded | |
| torch.library | `custom_op`, `register_autograd`, `register_fake`, `register_vmap`, `register_autocast`, `opcheck`, `Library` | stable | core/38 | `triton_op` and `wrap_triton` need Triton and a GPU: shown, skipped |
| torch.overrides | `__torch_function__` protocol and helpers | stable | core/38 | |
| torch.nativert | (the page has headings but documents no Python API) | | skipped | Nothing public to call from Python in 2.15 |
| torch._inductor AOT (from the package) | `aoti_compile_and_package`, `aoti_load_package` | not in the Reference API | core/37 | Documented in the torch.compile user guide; needs a C++ compiler |

## Performance and devices

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.profiler | `profile`, `record_function`, `schedule`, `tensorboard_trace_handler`, Chrome trace export, memory profiling | stable | core/39 | |
| torch.profiler › Intel Instrumentation and Tracing Technology APIs | `itt.*` | stable | skipped | Needs Intel VTune to see any output |
| torch.utils › flop counter | `flop_counter.FlopCounterMode`, `register_flop_formula` | stable | core/39 | |
| torch.utils › other | `swap_tensors`, `set_module`, `rename_privateuse1_backend`, `generate_methods_for_privateuse1_backend`, `get_cpp_backtrace` | stable | core/38 | PrivateUse1 backend helpers are shown, not exercised (they need a C++ backend) |
| Benchmark Utils | `benchmark.Timer`, `Compare`, `Fuzzer`, `blocked_autorange` | stable | core/40 | |
| Benchmark Utils › Callgrind | `Timer.collect_callgrind`, `CallgrindStats` | stable | core/40 | Linux with valgrind only |
| torch.backends | `cpu`, `mkl`, `mkldnn`, `openmp`, `opt_einsum`, `nnpack`, `mha`, `xeon`, `python_native`; `kleidiai` (from the package) | stable | core/40 | Reported as a capability table for the current machine |
| torch.backends › GPU backends | `cuda`, `cudnn`, `cusparselt`, `miopen`, `mps` | stable | core/41 | Flags are read everywhere; effects need the device |
| torch.__config__ | `show`, `parallel_info` | stable | core/40 | |
| Torch Environment Variables | threading, CUDA, MPS, debugging variables | stable | core/40 | |
| torch.cpu | `current_device`, `synchronize`, `Stream`, `Event`, `get_capabilities` | stable | core/41 | |
| torch.accelerator | `current_accelerator`, device index, `synchronize`, memory statistics, `Graph`, `get_memory_info` | stable | core/41 | Queries run anywhere; memory, streams and `Graph` need an accelerator |
| torch.cuda › devices, RNG, streams and events, memory management | device queries, `Stream`, `Event`, `memory_*`, `MemPool` | stable | core/41 | CUDA only |
| torch.cuda › Graphs | `CUDAGraph`, `make_graphed_callables` | beta | core/41 | CUDA only |
| torch.cuda › NVTX, Jiterator, TunableOp | `nvtx.*`, `jiterator.*`, `tunable.*` | stable; Jiterator beta | core/41 | CUDA only; NVTX output needs an NVIDIA profiler |
| torch.cuda › Graph Kernel Annotations, Stream Sanitizer, GPUDirect Storage | `graph_annotations`, `CUDA Sanitizer`, `gds.*` | prototype | skipped | Prototype debugging tools; GDS also needs NVMe with the GDS driver |
| torch.cuda › Green Contexts | `green_contexts.*` | experimental | skipped | Needs recent NVIDIA driver features |
| torch.cuda › Communication collectives | `comm.broadcast`, `scatter`, `gather` | stable | skipped | Needs two or more GPUs |
| Understanding CUDA Memory Usage | `memory._record_memory_history`, `_dump_snapshot` | stable | core/41 | CUDA only |
| torch.mps | device, memory, `Stream`, profiler, `compile_shader` | stable | core/41 | Apple silicon only |
| torch.xpu | device, memory, streams, `XPUGraph` | stable | core/41 | Intel GPU only |
| torch.mtia, torch.mtia.memory, torch.mtia.mtia_graph | MTIA device interfaces | stable | skipped | The backend is implemented outside PyTorch for Meta hardware |

## Parallel and distributed

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.multiprocessing (linked from torch.utils and notes) | sharing strategies, shared-memory tensors, `spawn`, Hogwild | stable | core/42 | |
| torch.futures | `Future`, `collect_all`, `wait_all` | stable | core/42 | |
| torch.distributed › Backends, Basics, Initialization, Shutdown | `init_process_group`, `is_available`, backend queries, `destroy_process_group` | stable | core/43 | gloo on CPU processes; NCCL is not built for Windows |
| torch.distributed › Groups, Point-to-point, Collectives, Object collectives | `new_group`, `send`, `recv`, `all_reduce`, `broadcast`, `scatter`, `gather`, `barrier`, `*_object*` | stable | core/43 | |
| torch.distributed › DeviceMesh | `init_device_mesh`, `DeviceMesh` | stable | core/45 | |
| torch.distributed › Distributed Key-Value Store | `TCPStore`, `FileStore`, `HashStore` | stable | core/43 | |
| torch.distributed › Profiling, Debugging, Logging | `monitored_barrier`, `TORCH_DISTRIBUTED_DEBUG`, debug HTTP server | stable | core/43 | |
| torch.distributed › Launch and Spawn utilities | `torchrun`, `torch.multiprocessing.spawn` | stable | core/44 | `torch.distributed.launch` is excluded |
| torch.distributed › Multi-GPU collective functions | `nn.parallel` collectives across GPUs | stable | skipped | Needs two or more GPUs |
| torch.distributed › Optimization with Symmetric Memory | NCCL symmetric kernels, copy-engine collectives | experimental | skipped | Needs NCCL and several GPUs |
| torch.distributed › TorchComms and third-party backends | `torchcomms` backend | stable | skipped | Needs the separate torchcomms package and NCCL |
| torch.distributed › Watchdog, fault-tolerant reconfiguration, one-sided transports | newer fault-tolerance features | experimental | skipped | NCCL only |
| torch.distributed.tensor | `DTensor`, `distribute_tensor`, `distribute_module`, placements, factory functions | alpha | core/45 | |
| torch.distributed.tensor.parallel | `parallelize_module`, `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel` | experimental | core/45 | |
| torch.distributed.fsdp.fully_shard | FSDP2: `fully_shard`, `FSDPModule`, `MixedPrecisionPolicy`, `OffloadPolicy` | stable | core/45 | Shown on gloo if it initializes on CPU; otherwise the reason is shown |
| FullyShardedDataParallel | FSDP1 wrapper class | legacy | excluded | See Excluded: FSDP1 |
| Generic Join Context Manager | `algorithms.Join`, `Joinable`, `JoinHook` | stable | core/44 | |
| Torch Distributed Elastic | `torchrun`, agents, rendezvous | stable | core/44 | Single-node launch only. Not on native Windows: in 2.15 its rendezvous stores require libuv, which the Windows build lacks |
| Distributed Optimizers | `ZeroRedundancyOptimizer`, `PostLocalSGDOptimizer` | stable | core/44 | `DistributedOptimizer` belongs to RPC: core/47 |
| DDP Communication Hooks | `default_hooks`, `powerSGD_hook`, `debugging_hooks` | stable | core/44 | |
| Pipeline Parallelism | `pipelining.pipeline`, `PipelineStage`, schedules | alpha | core/46 | |
| PyTorch Symmetric Memory | `_symmetric_memory` | alpha | skipped | CUDA with NVSHMEM only |
| torch.distributed.checkpoint | `save`, `load`, `FileSystemWriter`, planners, `async_save` | stable | core/46 | |
| Distributed RPC Framework | `rpc.init_rpc`, `rpc_sync`, `rpc_async`, `remote`, `RRef`, distributed autograd | maintenance | core/47 | Docs: "stable and in maintenance mode"; not available on Windows |

## Utilities

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torch.utils.dlpack | `from_dlpack`, `__dlpack__` | stable | core/13 | `to_dlpack` is the legacy spelling |
| torch.hub | `load`, `list`, `help`, `load_state_dict_from_url`, `get_dir` | stable | core/48 | Network access behind a toggle; a local repository is used by default |
| torch.utils.model_zoo | `load_url` | stable | core/48 | The page says "Moved to torch.hub" |
| torch.package | `PackageExporter`, `PackageImporter`, dependency rules | stable | core/48 | |
| torch.testing | `assert_close`, `make_tensor` | stable | core/49 | |
| torch.monitor | `Event`, `Stat`, `register_event_handler`, `TensorboardEventHandler` | prototype | core/49 | |
| torch.utils.cpp_extension | `load`, `load_inline`, `CppExtension`, `include_paths` | stable | core/50 | Optional: needs a C++ compiler (MSVC on Windows) |
| Quantization | `torch.ao.quantization`, quantized dtypes and modules | legacy | excluded | See Excluded: quantization |
| JIT Utils - torch.utils.jit | `log_extract` helpers for TorchScript fusers | legacy | excluded | See Excluded: TorchScript |
| torch.utils.mobile_optimizer | `optimize_for_mobile` | deprecated | excluded | See Excluded: mobile |

---

# Part 2: Ecosystem

## tensordict 0.15.7 (active)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| TensorDict | `TensorDict`, `TensorDictBase`, `TensorCollection`, batch size, nested keys, locking | stable | tensordict/01 | |
| Constructors and importers | `from_dict`, `from_module`, `from_dataclass`, `from_namedtuple`, `from_pytree`, `from_struct_array`, `from_pandas`, `from_csv`, `from_json` | stable | tensordict/01, tensordict/04 | pandas is present through executorch; otherwise skipped with the reason |
| Indexing, reshaping, arithmetic, reductions | indexing, `view`, `permute`, `apply`, `named_apply`, math ops, `group_by` | stable | tensordict/01 | |
| TensorClass | `tensorclass`, `TensorClass`, `MetaData`, `TensorAttrs` | stable | tensordict/02 | |
| TypedTensorDict | `TypedTensorDict` | experimental | tensordict/02 | The installed docstring calls it experimental |
| Non-tensor and unbatched data | `NonTensorData`, `NonTensorStack`, `UnbatchedTensor` | stable; `UnbatchedTensor` experimental | tensordict/02 | |
| Stacking and variable-size data | `stack`, `cat`, `lazy_stack`, `LazyStackedTensorDict`, `dense_stack_tds`, `pad`, `pad_sequence`, `PackLayout` | stable | tensordict/03 | |
| Memory-mapped storage | `MemoryMappedTensor`, `memmap`, `load_memmap`, `save`, `load`, `from_consolidated` | stable | tensordict/04 | |
| Other storage backends | `PersistentTensorDict` (HDF5), `from_h5`, `from_zarr`, `from_arrow`, `from_parquet`, `to_safetensors` | stable | tensordict/04 | Each needs an extra package (h5py, zarr, pyarrow, safetensors) that is not a dependency; the demo skips with the reason without them and has not been run here |
| tensordict.store | `TensorDictStore` (Redis and similar) | stable | skipped | Needs a running key-value server |
| Distributed tensordicts | `TensorDictServer`, `TensorDictPipe`, `send_tensordict`, `recv_tensordict` | stable | skipped | Built on UCX and needs the ucxx package; sharing between local processes is shown in tensordict/06 with shared memory and memmaps |
| tensordict.nn modules | `TensorDictModule`, `TensorDictSequential`, `TensorDictModuleWrapper`, `WrapModule`, `dispatch`, `set_skip_existing` | stable | tensordict/05 | |
| tensordict.nn probabilistic | `ProbabilisticTensorDictModule`, `ProbabilisticTensorDictSequential`, `CompositeDistribution`, `InteractionType`, `NormalParamExtractor`, distributions | stable | tensordict/05 | |
| tensordict.nn parameters and ensembles | `TensorDictParams`, `EnsembleModule`, `functional_vmap` | stable | tensordict/06 | |
| Compile, func and export interop | `torch.compile`, `torch.func`, `torch.export` over tensordicts | stable | tensordict/06 | Compile part guarded |
| `CudaGraphModule` | CUDA graphs for tensordict modules | stable | skipped | CUDA only |
| tensordict.prototype | `symbolic_trace`, `TDGraphModule` | prototype | tensordict/06 | Labeled prototype |
| Utilities | `assert_close`, `is_tensor_collection`, `set_printoptions`, `timeit`, `expand_right` | stable | tensordict/01 | |

## torchvision 0.29.2 (active)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Transforms › V2 geometry | `Resize`, `RandomResizedCrop`, `RandomAffine`, `RandomPerspective`, `ElasticTransform`, `Pad`, crops and flips | stable | torchvision/01 | |
| Transforms › V2 color and photometric | `ColorJitter`, `Grayscale`, `GaussianBlur`, `GaussianNoise`, `RandomPhotometricDistort`, `JPEG`, `Normalize` | stable | torchvision/01 | |
| Transforms › V2 conversion | `ToImage`, `ToDtype`, `ToPureTensor`, `PILToTensor`, `ToPILImage` | stable | torchvision/01 | |
| Transforms › V2 composition | `Compose`, `RandomApply`, `RandomChoice`, `RandomOrder`, `Lambda` | stable | torchvision/02 | |
| Transforms › V2 auto-augmentation | `AutoAugment`, `RandAugment`, `TrivialAugmentWide`, `AugMix` | stable | torchvision/02 | |
| Transforms › V2 CutMix and MixUp | `CutMix`, `MixUp` | stable | torchvision/02 | |
| Transforms › V2 functionals and kernels | `v2.functional.*`, `register_kernel`, custom `Transform` | stable | torchvision/02 | |
| Transforms › V2 detection helpers | `RandomIoUCrop`, `RandomZoomOut`, `SanitizeBoundingBoxes`, `ClampBoundingBoxes`, `ClampKeyPoints`, `ConvertBoundingBoxFormat` | stable | torchvision/03 | |
| Transforms › V2 video | `UniformTemporalSubsample` | stable | torchvision/03 | |
| Transforms › V1 API Reference | `torchvision.transforms.*` | legacy | excluded | See Excluded: transforms v1 |
| Transforms › Torchscript support | scripting transforms | legacy | excluded | See Excluded: TorchScript |
| TVTensors | `Image`, `Video`, `BoundingBoxes`, `BoundingBoxFormat`, `Mask`, `KeyPoints`, `wrap`, `set_return_type` | stable | torchvision/03 | |
| Models › weights API | `get_model`, `get_weight`, `list_models`, `get_model_weights`, weight enums and their transforms | stable | torchvision/04 | Random weights by default; pretrained weights behind the download toggle |
| Models › Classification | ResNet, ConvNeXt, EfficientNet, ViT, Swin, MobileNet, RegNet and every other family | stable | torchvision/04 | One small model per family is built and run |
| Models › Quantized classification | `models.quantization.*` | legacy | excluded | Built on `torch.ao.quantization` |
| Models › Semantic Segmentation | DeepLabV3, FCN, LRASPP | stable | torchvision/05 | |
| Models › Object Detection, Instance Segmentation, Keypoints | Faster R-CNN, RetinaNet, FCOS, SSD, SSDLite, Mask R-CNN, Keypoint R-CNN | stable | torchvision/05 | |
| Models › Video Classification | R3D, MC3, R(2+1)D, S3D, MViT, Swin3D | stable | torchvision/06 | |
| Models › Optical Flow | RAFT | stable | torchvision/06 | |
| Operators › Detection and Segmentation | `nms`, `batched_nms`, `roi_align`, `roi_pool`, `ps_roi_*`, `MultiScaleRoIAlign`, `FeaturePyramidNetwork`, `masks_to_boxes` | stable | torchvision/07 | |
| Operators › Box Operators | `box_iou`, `generalized_box_iou`, `box_convert`, `box_area`, `clip_boxes_to_image` | stable | torchvision/07 | |
| Operators › Losses | `sigmoid_focal_loss`, GIoU, DIoU and CIoU losses | stable | torchvision/07 | |
| Operators › Layers | `Conv2dNormActivation`, `DeformConv2d`, `DropBlock2d`, `SqueezeExcitation`, `StochasticDepth`, `FrozenBatchNorm2d`, `MLP`, `Permute` | stable | torchvision/07 | |
| Utils | `make_grid`, `draw_bounding_boxes`, `draw_segmentation_masks`, `draw_keypoints`, `flow_to_image`, `save_image` | stable | torchvision/08 | |
| Datasets › Built-in datasets | all built-in datasets (about 70) | stable | torchvision/09 | `FakeData` by default; MNIST and CIFAR-10 behind the download toggle; the rest are listed, not downloaded |
| Datasets › Base classes | `VisionDataset`, `DatasetFolder`, `ImageFolder` | stable | torchvision/09 | Run on a generated folder |
| Datasets › Transforms v2 | `wrap_dataset_for_transforms_v2` | stable | torchvision/09 | |
| Feature extraction | `create_feature_extractor`, `get_graph_node_names` | stable | torchvision/10 | |
| Decoding and Encoding images | `torchvision.io.*` | deprecated in 0.29 | excluded | See Excluded: torchvision.io |
| Image and video backends | `set_image_backend`, `set_video_backend` | legacy | excluded | Video backends went with the old video I/O |

## torchcodec 1.0.0 (active)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| decoders › VideoDecoder | indexing, `get_frames_at`, `get_frames_played_at`, `seek_mode`, `dimension_order` | stable | torchcodec/01 | Needs FFmpeg; a small clip is generated first |
| Frames and metadata | `Frame`, `FrameBatch`, `VideoStreamMetadata`, `ContainerMetadata`, `get_container_metadata` | stable | torchcodec/01 | |
| decoders › AudioDecoder, WavDecoder | `get_all_samples`, `get_samples_played_in_range`, `AudioSamples`, `AudioStreamMetadata` | stable | torchcodec/02 | |
| encoders › AudioEncoder | `to_file`, `to_tensor`, `to_file_like` | stable | torchcodec/02 | |
| encoders › VideoEncoder | codec, quality and pixel-format options | stable | torchcodec/03 | |
| samplers | `clips_at_random_indices`, `clips_at_regular_indices`, `clips_at_random_timestamps`, `clips_at_regular_timestamps` | stable | torchcodec/03 | |
| transforms | `DecoderTransform`, `Resize`, `CenterCrop`, `RandomCrop` | stable | torchcodec/03 | |
| Image decoding | `decode_image`, `decode_jpeg`, `decode_png`, `decode_webp`, `decode_gif`, `ImageReadMode`, `get_image_metadata` | stable | torchcodec/04 | No FFmpeg needed |
| Image decoding › AVIF and HEIC | `decode_avif`, `decode_heic` | stable | torchcodec/04 | Shown; skipped if the build lacks the codec |
| Image encoding | `JpegEncoder`, `PngEncoder` | stable | torchcodec/04 | |
| Demuxing and packets | `Demuxer`, `Packet`, `VideoPacketDecoder`, `AudioPacketDecoder`, `ColorConverter`, `AudioConverter`, codec parameters | stable | torchcodec/05 | New in 1.0 |
| CUDA decoding and encoding | `device="cuda"`, `set_cuda_backend`, NVDEC cache controls, `CpuFallbackStatus` | stable | skipped | Needs an NVIDIA GPU with NVDEC and NVENC |

## torchaudio 2.11.1 (maintenance phase)

No new features are being added. File I/O moved to torchcodec; `torchaudio.load` and `torchaudio.save` are now aliases that call it.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torchaudio › I/O | `load`, `save`, `load_with_torchcodec`, `save_with_torchcodec` | maintenance | torchaudio/01 | Needs the `codec` extra and FFmpeg |
| functional › Utility | `amplitude_to_DB`, `DB_to_amplitude`, `resample`, `mu_law_*`, `melscale_fbanks`, `create_dct`, `mask_along_axis`, `preemphasis` | maintenance | torchaudio/01, torchaudio/02 | |
| functional › Feature Extractions | `spectrogram`, `inverse_spectrogram`, `griffinlim`, `compute_deltas`, `detect_pitch_frequency`, `spectral_centroid`, `sliding_window_cmn`, `vad`, `loudness` | maintenance | torchaudio/02 | |
| functional › Filtering | biquad family, `lfilter`, `filtfilt`, `overdrive`, `phaser`, `flanger`, `convolve`, `fftconvolve`, `add_noise`, `speed`, `pitch_shift` | maintenance | torchaudio/03 | |
| functional › Forced Alignment | `forced_align`, `merge_tokens`, `TokenSpan` | maintenance | torchaudio/04 | |
| functional › Loss | `rnnt_loss` | maintenance | torchaudio/04 | |
| functional › Multi-channel | `psd`, `mvdr_weights_*`, `rtf_*`, `apply_beamforming` | maintenance | torchaudio/05 | |
| functional › Metric | `edit_distance`, `frechet_distance` | maintenance | torchaudio/05 | |
| transforms › Utility and Feature Extractions | `Spectrogram`, `MelSpectrogram`, `MFCC`, `LFCC`, `GriffinLim`, `InverseMelScale`, `Resample`, `AmplitudeToDB`, `Vad`, `Loudness` | maintenance | torchaudio/02 | |
| transforms › Augmentations | `TimeMasking`, `FrequencyMasking`, `TimeStretch`, `SpeedPerturbation`, `AddNoise`, `PitchShift`, `Fade`, `Vol` | maintenance | torchaudio/03 | |
| transforms › Loss | `RNNTLoss` | maintenance | torchaudio/04 | |
| transforms › Multi-channel | `PSD`, `MVDR`, `RTFMVDR`, `SoudenMVDR` | maintenance | torchaudio/05 | |
| compliance.kaldi | `fbank`, `mfcc`, `spectrogram` | maintenance | torchaudio/02 | |
| models | Wav2Vec2, HuBERT, WavLM, Conformer, ConvTasNet, HDemucs, Emformer, RNNT, Tacotron2, WaveRNN, DeepSpeech, Wav2Letter, Squim | maintenance | torchaudio/04 | Random weights; forward pass and shapes |
| models.decoder › CTC Decoder | `ctc_decoder`, `CTCDecoder` | maintenance | skipped | Needs the flashlight-text package, whose newest wheels stop at Python 3.12 |
| models.decoder › CUDA CTC Decoder | `cuda_ctc_decoder` | maintenance | skipped | CUDA only |
| pipelines | 40 pretrained bundles: ASR, SSL, forced alignment, TTS, source separation, Squim | maintenance | torchaudio/06 | Bundle metadata by default; weights behind the download toggle |
| datasets | 21 datasets | maintenance | torchaudio/06 | YESNO (small) behind the download toggle; the rest are listed |

## torchdata 0.11.0 (low activity)

Only two APIs remain. DataPipes and DataLoader2 were removed in 0.10.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torchdata.nodes | `BaseNode`, `Loader`, `IterableWrapper`, `MapStyleWrapper`, `SamplerWrapper`, `Mapper`, `ParallelMapper`, `Batcher`, `Unbatcher`, `Prefetcher`, `PinMemory`, `MultiNodeWeightedSampler`, `StopCriteria`, `Stateful` | beta | torchdata/01 | Includes the migration from `torch.utils.data`. The docs site (built from main) also lists `Filter`, `Header` and `Cycler`; they are not in 0.11.0 |
| Stateful DataLoader | `StatefulDataLoader`, mid-epoch `state_dict` and `load_state_dict` | stable | torchdata/02 | |

## torchao 0.18.0 (new feature work minimized)

The stable docs are for 0.17; rows marked "from the package" were checked against the installed 0.18.0.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torchao.quantization › main API | `quantize_`, `FqnToConfig`, `Int8WeightOnlyConfig`, `Int8DynamicActivationInt8WeightConfig`, `Int4WeightOnlyConfig`, `IntxWeightOnlyConfig`, `Int8DynamicActivationIntxWeightConfig` | stable | torchao/01 | Float versus quantized: size, accuracy, speed |
| torchao.quantization › float8 inference configs | `Float8WeightOnlyConfig`, `Float8DynamicActivationFloat8WeightConfig`, `Float8DynamicActivationInt4WeightConfig` | stable | torchao/01 | Applying the config runs on CPU; fast kernels need a recent CUDA GPU |
| torchao.quantization › tensor options | `KernelPreference`, `PackingFormat`, `QuantizeTensorKwargs`, granularity classes | stable | torchao/01 | |
| torchao.quantization.qat | `QATConfig`, `QATStep`, `IntxFakeQuantizeConfig`, `FakeQuantizedLinear`, `FakeQuantizedEmbedding`, fake quantizers | stable | torchao/02 | |
| torchao.quantization.qat › older quantizer classes | `Int8DynActInt4WeightQATQuantizer`, `Int4WeightOnlyQATQuantizer`, `ComposableQATQuantizer`, `*QuantizationAwareTrainingConfig` | legacy | excluded | Replaced by `QATConfig` |
| torchao.sparsity | `sparsify_`, `WandaSparsifier`, `PerChannelNormObserver`, `apply_fake_sparsity`, `semi_sparse_weight` | stable | torchao/03 | Semi-structured speedup needs CUDA |
| PT2E Quantization | `torchao.quantization.pt2e`: `prepare_pt2e`, `prepare_qat_pt2e`, `convert_pt2e`, `Quantizer`, observers, fake quantizers | stable | torchao/04 | Replacement for `torch.ao.quantization` graph mode |
| torchao.float8 | `convert_to_float8_training`, `Float8LinearConfig`, `Float8LinearRecipeName`, `CastConfig`, `ScalingType` | stable | torchao/05 | Conversion, configs and training run on CPU through an emulated scaled matmul (slower than float32); the speed-up needs a GPU with compute capability 8.9 or newer |
| torchao.prototype | `mx_formats` (MX, NVFP4), `quant_logger`, `attention`, `quantization` (UIntx) | prototype | torchao/06 | Labeled prototype; hardware-specific parts skipped |
| torchao.prototype (from the package) | `autoround`, `awq`, `gptq`, `smoothquant`, `spinquant`, `hqq`, `parq`, `moe_training`, `blockwise_fp8_*` | prototype | skipped | Research code without API docs; most need an LLM and a GPU |
| torchao.optim (from the package) | low-bit and CPU-offload optimizers | not in the docs | skipped | Undocumented in the API reference |
| Core types | `AOBaseConfig`, `TorchAOBaseTensor` | stable | torchao/01 | |

## ExecuTorch 1.6.0 (active)

The stable docs are for 1.5. The C++ runtime is outside the scope of a Python study app.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Export API Reference | `to_edge`, `to_edge_transform_and_lower`, `EdgeProgramManager`, `ExecutorchProgramManager`, `.pte` serialization | stable | executorch/01 | |
| Export API Reference › backend lowering | `to_backend`, `LoweredBackendModule`, partitioners | stable | executorch/02 | |
| Backends › XNNPACK | `XnnpackPartitioner`, delegated versus portable ops | stable | executorch/02 | Runs on CPU on Linux, Windows and macOS |
| Backends › others (from the package) | Core ML, MPS, MLX, Vulkan, WebGPU, Qualcomm, MediaTek, Arm, NXP, OpenVINO, CUDA | varies | skipped | Each needs its vendor SDK or hardware; listed with requirements |
| Runtime Python API Reference | `Runtime`, `Program`, `Method`, `OperatorRegistry`, `MethodMeta` | stable | executorch/03 | Eager versus `.pte` outputs and latency |
| Quantization (from the package) | `XNNPACKQuantizer` with the torchao PT2E flow | stable | executorch/04 | Float versus quantized size and accuracy |
| Developer tools | `generate_etrecord`, `parse_etrecord`, `ETRecord`, `Inspector`, `Event`, `EventBlock`, `BundledProgram`, ETDump, visualization | stable | executorch/05 | |
| Runtime API Reference (C++) and C++ tutorials | `Module`, `Tensor`, memory management | stable | skipped | C++ only |
| API Life Cycle and Deprecation Policy | policy page | | skipped | Nothing to run |
| Training extension (from the package) | `executorch.extension.training` | experimental | skipped | Needs the training runtime built from source |

## Captum 0.9.0 (active)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Attribution › gradient-based | `IntegratedGradients`, `Saliency`, `InputXGradient`, `DeepLift`, `DeepLiftShap`, `GradientShap`, `GuidedBackprop`, `Deconvolution`, `GuidedGradCam`, `LRP` | stable | captum/01 | |
| Attribution › perturbation-based | `Occlusion`, `FeatureAblation`, `FeaturePermutation`, `ShapleyValueSampling`, `ShapleyValues`, `Lime`, `LimeBase`, `KernelShap` | stable | captum/02 | |
| NoiseTunnel | `NoiseTunnel` (SmoothGrad, VarGrad) | stable | captum/03 | |
| Utilities › visualization | `visualize_image_attr`, `visualize_image_attr_multiple`, `visualize_timeseries_attr`, `visualize_text` | stable | captum/03 | |
| Utilities › baselines and embeddings | `ProductBaselines`, `TokenReferenceBase`, `InterpretableEmbeddingBase`, `configure_interpretable_embedding_layer` | stable | captum/03 | |
| Utilities › linear models | `SkLearnLasso`, `SGDLasso`, `SkLearnLinearModel` (in `captum._utils.models`) | stable | captum/02 | Used as Lime surrogates |
| Layer Attribution | `LayerGradCam`, `LayerConductance`, `LayerIntegratedGradients`, `LayerActivation`, `InternalInfluence`, `LayerDeepLift`, `LayerGradientShap`, `LayerLRP`, `LayerFeatureAblation` | stable | captum/04 | |
| Neuron Attribution | `NeuronConductance`, `NeuronGradient`, `NeuronIntegratedGradients`, `NeuronDeepLift`, `NeuronGuidedBackprop`, `NeuronFeatureAblation` | stable | captum/04 | |
| Metrics | `infidelity`, `sensitivity_max` | stable | captum/05 | |
| Robustness | `FGSM`, `PGD`, `MinParamPerturbation`, `AttackComparator` | stable | captum/05 | |
| Concept-based Interpretability | `TCAV`, `Concept`, `Classifier`, `ConceptInterpreter` | stable | captum/06 | |
| Influential Examples | `TracInCP`, `TracInCPFast`, `TracInCPFastRandProj`, `SimilarityInfluence` | stable | captum/06 | |
| LLM Attribution Classes | `LLMAttribution`, `LLMGradientAttribution`, `TextTemplateInput`, `TextTokenInput`, `LLMAttributionResult` | stable | captum/07 | A tiny character-level model built in the topic; a real model behind the download toggle |
| Module | `BinaryConcreteStochasticGates`, `GaussianStochasticGates` | stable | captum/07 | |
| Base Classes | `Attribution`, `GradientAttribution`, `PerturbationAttribution`, `LayerAttribution`, `NeuronAttribution` | stable | captum/01 | Shown as the class hierarchy |
| Captum Insights | interactive widget | retired after 0.8 | excluded | |

## Opacus 1.6.0 (active)

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Privacy Engine | `PrivacyEngine.make_private`, `make_private_with_epsilon`, `get_epsilon`, checkpoints | stable | opacus/01 | Privacy versus accuracy curves |
| GradSampleModule | `GradSampleModule`, per-layer grad samplers, `grad_sample_mode` (`hooks`, `functorch`, `ew`) | stable | opacus/02 | Compared with `torch.func` per-sample gradients |
| Optimizers › DPOptimizer, DPPerLayerOptimizer | clipping and noise step by step, `AdaClipDPOptimizer` | stable | opacus/02 | |
| DP Data Loader, Uniform Sampler | `DPDataLoader`, Poisson sampling, `UniformWithReplacementSampler` | stable | opacus/04 | |
| Privacy Accounting | `RDPAccountant`, `GaussianAccountant`, `PRVAccountant`, `IAccountant`, `create_accountant` | stable | opacus/03 | |
| Noise Scheduler | `ExponentialNoise`, `LambdaNoise`, `StepNoise`, grad-clip schedulers | stable | opacus/03 | |
| Scripts › Compute DP-SGD Privacy | `compute_dp_sgd_privacy` | stable | skipped | The `opacus.scripts` module is not shipped in the 1.6.0 wheel; opacus/03 computes the same numbers with the accountants |
| ModuleValidator | `ModuleValidator.validate`, `fix`, `is_valid` | stable | opacus/04 | |
| DP Layers | `DPLSTM`, `DPGRU`, `DPRNN`, `DPMultiheadAttention` | stable | opacus/04 | |
| Batch Memory Manager | `BatchMemoryManager` | stable | opacus/04 | |
| GradSampleModuleFastGradientClipping | ghost clipping, `DPOptimizerFastGradientClipping`, `DPLossFastGradientClipping` | stable | opacus/05 | |
| Distributed | `DifferentiallyPrivateDistributedDataParallel`, `DistributedDPOptimizer`, distributed per-layer and fast-clipping optimizers | stable | opacus/05 | Two CPU processes with gloo |
| Utils | module, tensor and packed-sequence helpers | stable | opacus/02 | Used where needed |
| FSDP fast gradient clipping (from the package) | `FSDPOptimizerFastGradientClipping` | not in the docs | skipped | Needs several GPUs |
| Lightning integration (from the package) | `opacus.lightning` | not in the docs | skipped | Needs PyTorch Lightning, which is not an official PyTorch library |

## TorchRL 0.15.0 (active)

TorchRL documents 1565 objects, many of them wrappers for outside simulators and services. Everything that runs with torchrl alone is covered; each wrapper family is listed below with what it needs.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| torchrl.data › TensorSpec System | `Bounded`, `Unbounded`, `Categorical`, `OneHot`, `Composite`, `Binary`, `MultiCategorical`, `NonTensor` | stable | torchrl/01 | |
| torchrl.envs › Environment API | `EnvBase`, `rollout`, `step`, `reset`, `check_env_specs`, `step_mdp`, `EnvCreator` | stable | torchrl/01 | A custom environment is written in the topic |
| torchrl.envs › built-in environments | `PendulumEnv`, `TicTacToeEnv`, `FinancialRegimeEnv` | stable | torchrl/01 | Pure torch, no simulator needed |
| torchrl.envs › Transforms | `TransformedEnv`, `Compose`, `ObservationNorm`, `RewardSum`, `StepCounter`, `CatFrames`, `DoubleToFloat`, `InitTracker`, about 90 more | stable | torchrl/02 | A representative set by category; image transforms use synthetic pixels |
| torchrl.envs › Vectorized and Parallel Environments | `SerialEnv`, `ParallelEnv`, `AsyncEnvPool` | stable | torchrl/02 | |
| torchrl.envs › Library Wrappers | `GymEnv`, `DMControlEnv`, `BraxEnv`, `IsaacLabWrapper`, `HabitatEnv`, `PettingZooEnv`, `VmasEnv` and others | stable | skipped | Each needs its simulator package; `GymEnv` is shown when gymnasium is installed |
| torchrl.envs › MuJoCo environments | `HopperEnv`, `AntEnv`, `HumanoidEnv`, `MenagerieEnv`, macro-control primitives | stable | skipped | Needs MuJoCo |
| torchrl.envs › Multi-agent Environments | `MarlGroupMapType`, `check_marl_grouping` | stable | torchrl/10 | |
| torchrl.envs › Recorders | `VideoRecorder`, `TensorDictRecorder`, `PixelRenderTransform` | stable | torchrl/09 | |
| torchrl.envs › Model-based | `ModelBasedEnvBase`, `DreamerEnv` | stable | torchrl/10 | |
| torchrl.modules › networks | `MLP`, `ConvNet`, `DuelingCnnDQNet`, `NoisyLinear`, `LSTMModule`, `GRUModule` | stable | torchrl/03 | |
| torchrl.modules › actors and value operators | `Actor`, `ProbabilisticActor`, `QValueActor`, `ValueOperator`, `ActorValueOperator`, `TanhNormal`, `MaskedCategorical` | stable | torchrl/03 | |
| torchrl.modules › exploration | `EGreedyModule`, `AdditiveGaussianModule`, `OrnsteinUhlenbeckProcessModule` | stable | torchrl/03 | |
| torchrl.modules › planners, MCTS, world models | `CEMPlanner`, `MPPIPlanner`, `MCTSScore`, Dreamer modules, `DecisionTransformer` | stable | torchrl/10 | Planners and MCTS scores; Dreamer and DT modules are built, not trained |
| torchrl.modules › multi-agent | `MultiAgentMLP`, `MultiAgentConvNet`, `QMixer`, `VDNMixer` | stable | torchrl/10 | |
| torchrl.collectors › single node | `Collector`, `MultiSyncCollector`, `MultiAsyncCollector`, `AsyncCollector`, `Evaluator`, `split_trajectories` | stable | torchrl/04 | |
| torchrl.collectors › Weight Synchronization | `torchrl.weight_update`: shared-memory and multiprocess schemes | stable | torchrl/04 | |
| torchrl.collectors › Distributed Collectors | `DistributedCollector`, `RPCCollector`, `RayCollector`, submitit launcher | stable | skipped | Need Ray or submitit and a cluster |
| torchrl.data › Replay Buffers, Storage, Sampling | `ReplayBuffer`, `TensorDictReplayBuffer`, `PrioritizedReplayBuffer`, `LazyTensorStorage`, `LazyMemmapStorage`, `SliceSampler`, `PrioritizedSampler`, writers | stable | torchrl/05 | |
| Data layout: contiguous trajectories | trajectory keys, slice sampling | stable | torchrl/05 | |
| torchrl.data › Datasets | `D4RLExperienceReplay`, `MinariExperienceReplay`, `OpenXExperienceReplay`, `AtariDQNExperienceReplay` and others | stable | skipped | Each downloads a large offline dataset and needs its own package |
| torchrl.objectives › losses | `DQNLoss`, `ClipPPOLoss`, `A2CLoss`, `SACLoss`, `DDPGLoss`, `TD3Loss`, `REDQLoss`, `IQLLoss`, `CQLLoss`, `ReinforceLoss` and others | stable | torchrl/06 | Each loss is built and stepped once on fake data |
| torchrl.objectives › value estimators and updaters | `GAE`, `TD0Estimator`, `TDLambdaEstimator`, `VTrace`, `SoftUpdate`, `HardUpdate` | stable | torchrl/06 | |
| torchrl.objectives › multi-agent | `IPPOLoss`, `MAPPOLoss`, `QMixerLoss`, `MultiAgentGAE` | stable | torchrl/10 | |
| End-to-end on-policy training | PPO on `PendulumEnv` with live reward curves and TensorBoard | stable | torchrl/07 | |
| End-to-end off-policy training | DQN and SAC with replay buffers | stable | torchrl/08 | |
| torchrl.trainers | `Trainer`, hooks (`LogScalar`, `ReplayBufferTrainer`, `UpdateWeights`), algorithm trainers | stable | torchrl/09 | |
| TorchRL Configuration System | Hydra config dataclasses (`*Config`) | stable | torchrl/09 | A small config is instantiated; hydra-core is present through executorch, otherwise skipped |
| torchrl.record › loggers | `CSVLogger`, `TensorboardLogger`, `get_logger`, `generate_exp_name` | stable | torchrl/09 | W&B, MLflow, Trackio and Ray loggers need their services: skipped |
| Checkpointing | `Checkpoint`, `RunCheckpointer`, `CheckpointRotation`, adapters | stable | torchrl/09 | |
| Profiling collectors and envs | profiler hooks | stable | torchrl/04 | |
| torchrl._utils | `implement_for`, memory profiling helpers | stable | torchrl/01 | CUDA memory helpers skipped on CPU |
| LLM Interface | `ChatEnv`, `LLMCollector`, vLLM and SGLang wrappers, `GRPOLoss`, `SFTLoss`, `History` | stable | skipped | Needs transformers and a vLLM or SGLang server with a GPU |
| Vision-Language-Action (VLA) | VLA policies, action tokenizers, LeRobot adapters, `ToyVLAEnv` | stable | skipped | Needs LeRobot or OpenVLA weights |
| Rendering applications | `torchrl.render`: policy rollouts to video, MuJoCo viewer | stable | skipped | Needs MuJoCo or a pixel-rendering simulator |
| Service Registry and services workflow | `torchrl.services`, Ray services | stable | skipped | Needs Ray |
| Glossary | terms | | skipped | Nothing to run |

## torchrec 1.10.0 (active, Linux only)

The docs site documents 31 objects and still says 1.0.0. Most rows come from the package. On Windows and macOS every torchrec topic shows "fbgemm-gpu has no wheels for this platform" and skips.

| Docs section | Contents | Stability | Covered by | Note |
|---|---|---|---|---|
| Data Types | `JaggedTensor`, `KeyedJaggedTensor`, `KeyedTensor` | stable | torchrec/01 | |
| Modules › embedding configs and modules | `EmbeddingBagConfig`, `EmbeddingConfig`, `EmbeddingBagCollection`, `EmbeddingCollection` | stable | torchrec/02 | |
| Modules (from the package) | `MLP`, `CrossNet`, `DeepFM`, `FactorizationMachine`, feature processors, managed-collision modules | stable | torchrec/02 | |
| Models (from the package) | `DLRM`, `DLRM_DCN`, `SimpleDeepFMNN` | stable | torchrec/03 | Trained on synthetic click data |
| Datasets (from the package) | `RandomRecDataset` | stable | torchrec/03 | |
| Datasets (from the package) › Criteo, MovieLens | real datasets | stable | skipped | Multi-gigabyte downloads |
| Optimizers (from the package) | `KeyedOptimizerWrapper`, `RowWiseAdagrad`, `WarmupOptimizer`, gradient clipping | stable | torchrec/03 | |
| Metrics (from the package) | `RecMetricModule`, NE, AUC, calibration, accuracy, NDCG and others | stable | torchrec/04 | |
| Planner | `EmbeddingShardingPlanner`, `EmbeddingEnumerator`, `GreedyPerfPartitioner`, `ShardingPlan`, storage reservation | stable | torchrec/05 | |
| Model Parallel | `DistributedModelParallel`, sharders, sharding types | stable | torchrec/05 | Runs on 2 to 4 CPU processes over gloo with the four CPU sharding types; row-wise, table-row-wise and grid sharding are GPU-only and shown as a plan |
| Inference | `quantize_inference_model`, `shard_quant_model`, quantized embedding modules | stable | torchrec/05 | |
| Sparse ops with Triton (from the package) | `torchrec.sparse.triton_*` | not in the docs | skipped | Needs Triton and a GPU |

---

# API audit

`tools/audit_api.py` compares the APIs the topics declare with the objects listed in each library's Sphinx inventory. An object documented under several paths (for example `torch.nn.ELU` and `torch.nn.modules.activation.ELU`) counts once.

At the end of Phase 2 the core topics declare **1,806 of the 2,797** distinct documented `torch` classes, functions and exceptions (65%). The rest falls into these groups, counted by the tool:

| Undeclared objects | Count | Why |
|---|---|---|
| `torch.fx` passes and experimental internals | 237 | Pass infrastructure and research modules without usage docs; the public FX API is core/35 |
| GPU- or vendor-only APIs (`torch.cuda`, `torch.xpu`, `torch.mps`, cuDNN, MIOpen, symmetric memory) | 222 | Need hardware this project cannot test; core/41 shows the device-agnostic subset and the main per-backend calls |
| `torch.distributed` internals and specialised options | 163 | Planner, staging and storage internals, FSDP tuning setters, elastic agents; the user-facing APIs are core/43 to core/47 |
| Deprecated or legacy names | about 110 | Typed storages, `Variable`, `torch.svd`, `torch.lu`, `torch.norm`, `torch.range`, `set_default_tensor_type`, the old `weight_norm`/`spectral_norm` hooks, `torch.cpu.amp`, TorchScript parsers, the deprecated ONNX registration functions; see Excluded |
| In-place `name_` variants of functions that are shown | 71 | Same behaviour as the function, writing into the input |
| `torch.utils` internals (benchmark examples and helpers) | 64 | Example scripts and implementation modules of `torch.utils.benchmark` |
| Low-level ATen entry points behind public APIs | about 90 | `torch.lstm`, `torch.batch_norm_*`, `torch.mkldnn_*`, `torch.native_*`, `torch.*_copy`, functional losses re-exported at top level; the public `nn` and `nn.functional` forms are shown |
| Quantization | 30 | Excluded: use torchao |

Known real gaps, not yet demonstrated: the `torch.accelerator.random` functions (new in 2.15), `torch.hash_tensor`, `torch.export.pt2_archive`, and `torch.numa.binding`.

Run `uv run --no-sync python tools/audit_api.py --gaps torch` for the full list.

## Ecosystem libraries

At the end of Phase 3, counted the same way against each library's own inventory:

| Library | Documented | Declared | Share | What the undeclared objects are |
|---|---|---|---|---|
| torchvision | 504 | 324 | 64% | 133 per-model `*_Weights` enums (torchvision/04 shows the pattern and the registry API on a few models), 43 legacy v1 `transforms` classes (see Excluded), and the image and video backend getters and setters |
| torchaudio | 189 | 172 | 91% | CTC decoders (flashlight-text has no Python 3.13 wheels; the CUDA one needs a GPU) and helper classes nested in pipeline bundles |
| torchao | 65 | 51 | 78% | Older QAT quantizer classes (torchao/02 shows the `QATConfig` flow), FP8 FlashAttention-3 kernels (Hopper GPUs), an FSDP float8 helper |
| torchdata | 21 | 15 | 71% | `Cycler`, `Filter`, `Header`: on the docs site, which is built from main, but not in 0.11.0 |
| torchcodec | 56 | 53 | 95% | NVDEC cache and CUDA backend settings (GPU only) |
| torchrec | 19 | 19 | 100% | |
| torchrl | 954 | 229 | 24% | 229 trainer, hook and Hydra config classes, 160 environment wrappers for third-party simulators (Gym, Brax, DMControl, …) that are not installed, algorithm-specific losses and networks (Dreamer, Decision Transformer, distributional DQN), Ray and RPC collectors, weight-sync transports and the rendering package. torchrl/01 to 10 cover the core abstractions each of these builds on |
| tensordict | 131 | 106 | 81% | Small utilities (`is_floating`, `from_tuple`, `merge_tensordicts`, …), legacy lazy-stacking switches, `CudaGraphModule` (CUDA), and the remote `TensorDictStore` |
| executorch | 17 | 17 | 100% | |
| captum | 78 | 77 | 99% | `RandomBaselineKernelShap` |

Run `uv run --no-sync python tools/audit_api.py --gaps LIBRARY` for any of them.

# Excluded: deprecated or legacy APIs

These are not demonstrated. Each row names what to use instead and where this project shows the replacement.

| Excluded API | Status in the pinned release | Use instead | Shown in |
|---|---|---|---|
| TorchScript: `torch.jit.script`, `trace`, `torch.utils.jit` | Deprecated; emits `FutureWarning` ("switch to torch.compile or torch.export") | `torch.export` to serialize, `torch.compile` to speed up | core/33, core/32 |
| `torch.ao.quantization`, `torch.quantization`, quantized dtypes (`quint8`, `qint8`), `nn.quantized`, "Quantized Functions" | Deprecated; the docs send all quantization work to torchao | `torchao.quantization.quantize_`, `torchao.quantization.pt2e` | torchao/01, torchao/04 |
| `torch.cuda.amp.autocast`, `torch.cuda.amp.GradScaler` | Deprecated | `torch.amp.autocast("cuda")`, `torch.amp.GradScaler` | core/30 |
| `functorch` (package and shim) | Deprecated shim; standalone repository archived | `torch.func` | core/17 |
| `torch.onnx.export(dynamo=False)` (TorchScript exporter) | Deprecated | `torch.onnx.export(dynamo=True)` | core/36 |
| `torch.nn.utils.weight_norm`, `spectral_norm` (old hooks) | Deprecated | `torch.nn.utils.parametrizations.weight_norm`, `spectral_norm` | core/25 |
| `torch.distributed.launch` | Deprecated; warns | `torchrun` | core/44 |
| `torch.autograd.profiler` (legacy), `load_nvprof` | Legacy; `load_nvprof` deprecated in 2.15 | `torch.profiler` | core/39 |
| `torch.autograd.Variable` | Deprecated | plain tensors with `requires_grad` | core/14 |
| Lite Interpreter, `torch.utils.mobile_optimizer` | Deprecated; "PyTorch Mobile is no longer actively supported" | ExecuTorch | executorch/01 |
| `torch.utils.data` DataPipes (`IterDataPipe`, `MapDataPipe`) | Still exported, no longer documented | `torchdata.nodes` | torchdata/01 |
| FSDP1 `FullyShardedDataParallel` | Legacy; the docs advise migrating to FSDP2 | `torch.distributed.fsdp.fully_shard` | core/45 |
| Typed storages (`FloatStorage` and similar) | Legacy | `torch.UntypedStorage` | core/02 |
| `torchvision.io` (image decode, encode, file helpers) | Deprecated in 0.29 | torchcodec decoders and encoders | torchcodec/04 |
| `torchvision.transforms` (v1) | Legacy; the docs recommend v2 | `torchvision.transforms.v2` | torchvision/01 |
| `torchvision.models.quantization` | Built on `torch.ao.quantization` | torchao | torchao/01 |
| torchaudio `io`, `backend`, `sox_effects`, `kaldi_io`, `info` | Removed in 2.9 | torchcodec | torchcodec/02 |
| torchdata DataPipes, DataLoader2 | Removed in 0.10 | `torchdata.nodes` | torchdata/01 |
| torchao older QAT quantizer classes | Legacy | `QATConfig` with `quantize_` | torchao/02 |
| Captum Insights | Retired after 0.8 | `captum.attr.visualization` | captum/03 |

## Already removed from torch (mentioned for readers of older tutorials)

| API | Removed in | Use instead |
|---|---|---|
| Named tensors | 2.13 | plain dimensions, or `torch.func.vmap` and `einsum` |
| `torch.cholesky`, `torch.qr` | 2.14 | `torch.linalg.cholesky`, `torch.linalg.qr` |
| `torch.utils.bottleneck` | 2.10 | `torch.profiler` |

# Libraries not covered

| Library | Status | Why it has no topics |
|---|---|---|
| Helion | Active; listed in the docs footer | A kernel language that compiles to Triton: needs Linux and a GPU, which this project cannot test |
| Torch-TensorRT 2.15.0 | Active | Needs an NVIDIA GPU and TensorRT |
| torchtitan | Active; listed in the docs footer | A repository of large-scale training recipes, not a library API |
| kineto | Frozen while it is merged into PyTorch | Its features are shown through `torch.profiler` (core/39) |
| torchtext | Archived September 2025 | |
| TorchServe | Archived August 2025 | |
| torchtune | Unmaintained since 2025 | |
| torcharrow, multipy (torch::deploy), standalone functorch | Archived | |
| PyTorch on XLA | Deprecated; replaced by TorchTPU | |
| torcheval, TorchX, torchtnt | Not archived, but no release since 2023 to 2024 and not on either official list | |

The two official lists disagree. The docs.pytorch.org footer names ExecuTorch, Helion, torchao, kineto, torchtitan, TorchRL, torchvision, torchaudio, tensordict and XLA. The pytorch.org/domains page names torchaudio, torchtune, torchvision, torchrec, torchcodec, torchdata, TorchRL, tensordict and XLA, and is out of date (it still lists torchtune and XLA). Captum and Opacus are on neither list; they are included because they are maintained under the same organization and you named them.
