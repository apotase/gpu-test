# GPU 测试脚本

这个仓库提供三个单文件脚本，用于做 GPU 烤机、单卡计算峰值和多卡通信性能测试：

- `run_gpu_burn.sh`：使用 `gpu-burn` 做 GPU 压力测试。
- `run_torch_matmul_tflops.py`：使用 PyTorch GEMM 测每张 GPU 的 FP16、FP32、TF32 计算吞吐。
- `run_all_reduce_perf.sh`：使用 `nccl-tests` 的 `all_reduce_perf` 测多卡 all-reduce 带宽。

三个脚本都会使用前 N 张 GPU。例如输入 `4`，就使用 GPU `0,1,2,3`。

## GPU Burn 烤机

```bash
./run_gpu_burn.sh [--cuda-path PATH] [--compute CAP] <gpu_count> [duration_seconds]
```

示例：

```bash
./run_gpu_burn.sh 1 60
./run_gpu_burn.sh 8
./run_gpu_burn.sh --cuda-path /usr/local/cuda 1 60
CUDA_HOME=/usr/local/cuda ./run_gpu_burn.sh 1 60
```

参数：

- `gpu_count`：要烤机的 GPU 数量，使用 GPU ID `0..N-1`。
- `duration_seconds`：烤机时长，单位秒；默认 `3600`。

选项：

- `--cuda-path PATH`：手动指定 CUDA toolkit 路径。
- `--compute CAP`：手动指定 compute capability，例如 RTX 4090 可用 `8.9` 或 `89`。

依赖：

- `nvidia-smi`
- `git`
- `make`
- CUDA toolkit，路径下需要有 `bin/nvcc` 和 `include/cublas_v2.h`

如果 CUDA 自动检测失败，可以手动指定：

```bash
CUDA_HOME=/usr/local/cuda ./run_gpu_burn.sh <gpu_count> [duration_seconds]
./run_gpu_burn.sh --cuda-path /usr/local/cuda <gpu_count> [duration_seconds]
```

如果 CUDA 不在 `/usr/local/cuda`，把命令里的路径换成实际 CUDA toolkit 目录。

每次运行会生成日志目录：

```text
gpu_check_logs_gpu_burn_YYYYMMDD_HHMMSS/
```

关键文件：

- `gpu_burn/build.log`：clone 和构建日志
- `gpu_burn/run.log`：烤机运行日志
- `report/summary.md`：运行状态、退出码、GPU 列表、CUDA 路径和日志路径
- `nvidia_smi_gpus.txt`：检测到的 GPU 列表
- `nvidia_smi_compute.txt`：检测到的 compute capability

## PyTorch Matmul TFLOPS 计算测试

```bash
python3 run_torch_matmul_tflops.py <gpu_count>
```

示例：

```bash
python3 run_torch_matmul_tflops.py 8
python3 run_torch_matmul_tflops.py --sizes 4096,8192,12288,16384 --iters 20 --warmup 5 8
```

脚本默认会同时启动 N 个 worker，一起测试 GPU `0..N-1`，每张卡分别跑：

- `FP16`：`torch.float16` 矩阵乘。
- `FP32`：关闭 TF32 的 `torch.float32` 矩阵乘。
- `TF32`：打开 TF32 的 `torch.float32` 矩阵乘。

TFLOPS 按照矩阵乘 `2 * M * N * K / time` 计算。默认测试方阵尺寸：

```text
4096,8192,12288,16384
```

参数：

- `gpu_count`：要测试的 GPU 数量，使用 GPU ID `0..N-1`。

选项：

- `--sizes LIST`：逗号分隔的方阵尺寸列表，默认 `4096,8192,12288,16384`。
- `--iters N`：每个尺寸的正式测试迭代次数，默认 `20`。
- `--warmup N`：每个尺寸的 warmup 次数，默认 `5`。
- `--log-dir PATH`：手动指定日志目录。
- `--sequential`：改为逐张 GPU 测试，默认不启用。

依赖：

- `nvidia-smi`
- CUDA 可用的 PyTorch

每次运行会生成日志目录：

```text
gpu_check_logs_torch_tflops_YYYYMMDD_HHMMSS/
```

关键文件：

- `report/summary.md`：每张卡的 FP16/FP32/TF32 best TFLOPS、逐尺寸结果、整机 aggregate。
- `report/summary.json`：机器可读结果。
- `nvidia_smi_gpus.txt`：检测到的 GPU 列表。

## NCCL All-Reduce 性能测试

```bash
./run_all_reduce_perf.sh [OPTIONS] <gpu_count>
```

示例：

```bash
./run_all_reduce_perf.sh 8
./run_all_reduce_perf.sh --begin 1M --end 1G 4
./run_all_reduce_perf.sh --cuda-path /usr/local/cuda --nccl-path /path/to/nccl 8
NCCL_HOME=/path/to/nccl ./run_all_reduce_perf.sh 8
```

脚本会自动 clone 和构建 `nccl-tests`，然后运行：

```bash
all_reduce_perf -b <begin> -e <end> -f <factor> -n <iters> -w <warmup> -g <gpu_count>
```

参数：

- `gpu_count`：要参与 all-reduce 的 GPU 数量，使用 GPU ID `0..N-1`。

选项：

- `--cuda-path PATH`：手动指定 CUDA toolkit 路径。
- `--nccl-path PATH`：手动指定 NCCL 路径。
- `--begin SIZE`：起始消息大小，默认 `8M`。
- `--end SIZE`：结束消息大小，默认 `4G`。
- `--factor N`：消息大小递增倍数，默认 `2`。
- `--iters N`：每个消息大小的正式测试迭代次数，默认 `20`。
- `--warmup N`：每个消息大小的 warmup 次数，默认 `5`。

NCCL 路径需要包含：

```text
include/nccl.h
lib/libnccl.so*
```

如果 NCCL 自动检测失败，可以手动指定：

```bash
NCCL_HOME=/path/to/nccl ./run_all_reduce_perf.sh <gpu_count>
./run_all_reduce_perf.sh --nccl-path /path/to/nccl <gpu_count>
```

脚本也会自动兼容 pip/conda 安装的 NCCL，例如只有 `libnccl.so.2`、没有 `libnccl.so` 的情况。

每次运行会生成日志目录：

```text
gpu_check_logs_all_reduce_perf_YYYYMMDD_HHMMSS/
```

关键文件：

- `nccl_tests/build.log`：`nccl-tests` 构建日志
- `nccl_tests/run.log`：`all_reduce_perf` 运行日志
- `report/summary.md`：运行状态、退出码、GPU 列表、CUDA/NCCL 路径和日志路径
- `nvidia_smi_gpus.txt`：检测到的 GPU 列表

## Git Ignore

生成的日志目录和本地工具目录不会提交到 git：

```text
gpu_check_logs*/
gpu_check_logs_gpu_burn_*/
tools/
```
