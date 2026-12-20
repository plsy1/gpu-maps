# gpu-maps

[English](README.md) | 中文

GPU 插桩用的 map 存储库。插进 CUDA kernel 的探针把数据存在这里：占用的显存不随一次 launch 的线程数增长，数据在 GPU 上先合并，再送到 CPU。

插桩工具（下文称*宿主*）把探针里的每个 map 操作交给 gpu-maps，拿回执行这个操作的代码；设备端的数据布局、显存和把结果送回 CPU 的交付都由 gpu-maps 负责。目前接入的宿主：[bpftime](https://github.com/eunomia-bpf/bpftime)、[Neutrino](https://github.com/open-neutrino/neutrino) 和 [NVBit](https://github.com/NVlabs/NVBit)。

## 四种 map

| Map | 用途 | 显存 | 送到 CPU 的方式 |
|---|---|---|---|
| 求和数组 | 计数器和直方图：往 0..N-1 的 key 上累加 | key 数 x SM 数（向上取到 2 的幂）x 32 个分片 x 8 B，与 launch 大小无关 | 快照，各分片求和 |
| 每线程数组 | 每个线程一个值，跨 launch 保留 | key 数 x 线程数 x 值大小（线程数在创建时固定） | 快照 |
| 设备哈希表 | 以任意 32 位 key 累加和插入 | 固定行数 | 快照进 CPU 上的镜像 |
| 记录流 | 需要逐条送到 CPU 的事件 | 整个 GPU 共用一块：E 条记录，两个缓冲区轮流使用 | 交付线程成批送达；丢失都有计数，不会悄悄丢 |

只在一次 kernel 执行内部用到的状态（比如入口探针记下、出口探针读取的时间戳），留在宿主自己的寄存器或本地内存里。

设计思路和各部分的工作方式：[docs/DESIGN.md](docs/DESIGN.md)（英文）。

## 编译和安装

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build -j
ctest --test-dir build            # 加 -LE gpu：只跑不需要 GPU 的测试
cmake --install build
```

设备代码需要 sm_70 或更新的 GPU。`-DGPU_MAPS_WITH_CUDA=OFF` 只编布局、发射器和 `libgpu_maps_emit_c.so`。安装内容包括：两个共享 C 库（`libgpu_maps_emit_c.so.0`、`libgpu_maps_stream_c.so.0`）、给 C++ 宿主用的静态库、按源码目录结构放在 `include/gpu_maps/` 下的头文件、CMake 包和 pkg-config 文件。在别的项目里使用：

```cmake
find_package(gpu_maps 0.1 REQUIRED)
target_link_libraries(my_tool PRIVATE gpu_maps::stream_c gpu_maps::emit_c)  # C 接口
target_link_libraries(my_probes PRIVATE gpu_maps::device)  # nvcc 编译的探针：gpu_maps.cuh
```

或者用 `pkg-config --cflags --libs gpu-maps`（安装目录可以整体搬走，两种方式都按自己所在位置找）。每个 [Release](https://github.com/plsy1/gpu-maps/releases) 还附带一份 x86_64 Linux 预编译包（全部 5 个库和头文件，用 CUDA 12.4 在 Ubuntu 22.04 上编译）：两个 C 库在 glibc 2.35 和支持 CUDA 12 及以上的 NVIDIA 驱动下可用，只导出 C 接口；这份包由 CI 编译和链接，但没有在 x86_64 显卡上实际运行过（测量数据都来自 Jetson Orin）。在自己的源码树里编译 gpu-maps 的宿主（`add_subdirectory`，bpftime 就是这样）得到同样的 `gpu_maps::` 目标，并且不会安装 gpu-maps 的任何内容。版本号在 `capi/gpu_maps_version.h`；1.0 以前，次版本号升级可能改接口，补丁号升级不改（[CHANGELOG.md](CHANGELOG.md)）。

改了设备端源码或布局头文件之后，用 `make -C layout/devhash`、`make -C layout/recstream` 和 `make -C layout/recwait` 重新生成 PTX 头文件（需要 clang 16 或更新）；本意不改 PTX 的改动，重新生成后应逐字节不变。

| 目录 | 内容 |
|---|---|
| `layout/` | 设备端布局、设备端源码（共用 `ptx_forms.cuh`，每种 PTX 指令写法一个包装函数）和生成好的 PTX 头文件 |
| `emit/` | 发射器：给一个 map 操作，返回 PTX 文本 |
| `device/` | `gpu_maps.cuh`：给 nvcc 编译的探针用的同样一组操作 |
| `host/` | `gpu_maps_host.h`：宿主要实现的接口 |
| `store/`、`deliver/` | CPU 这边的 map 视图和交付 |
| `capi/` | C 接口：`libgpu_maps_emit_c.so`（发射器，不需要 CUDA）和 `libgpu_maps_stream_c.so`（应用进程里的 map） |

## 宿主怎么接入

### 探针是 PTX 的宿主（bpftime、Neutrino）

1. **打补丁时**（`libgpu_maps_emit_c.so`）：探针里的每个 map 操作，调用对应的发射器（`gpu_maps_c_sum_lookup`、`gpu_maps_c_array_lookup`、`gpu_maps_c_slot_add`、`gpu_maps_c_hash_lookup`、`gpu_maps_c_hash_update`、`gpu_maps_c_record_output`，等待模式的流用 `gpu_maps_c_record_output_wait`），传入 map 的设备地址和存放 key、值或记录的寄存器，用返回的文本替换这个操作。用到时，在模块第一个函数之前放一次 `gpu_maps_c_recstream_ptx()`、`gpu_maps_c_recwait_ptx()` 和 `gpu_maps_c_devhash_ptx()`。
2. **在应用进程里**（`libgpu_maps_stream_c.so`）：填好一个 `struct gpu_maps_host`，调用一次 `gpu_maps_c_set_host`，打开 map（`gpu_maps_c_stream_open` 或 `gpu_maps_c_stream_open_wait`、`gpu_maps_c_array_open`、`gpu_maps_c_hash_open`），把它们的设备地址交给第 1 步。
3. **读结果**：`gpu_maps_c_stream_poll`（成批的记录）、`gpu_maps_c_array_values`、`gpu_maps_c_hash_entries`，以及每个 map 的状态字（尝试数、丢失数、交付次数）。

### 探针用 nvcc 编译的宿主（NVBit）

跳过第 1 步：include `device/gpu_maps.cuh`（编译时加 `--expt-relaxed-constexpr -I layout`），在探针里调用 `gpu_maps_dev::sum_slot`、`array_slot`、`slot_add`、`record_output_words` 或 `record_output_wait_words`。记录请按 64 位字值传递（`record_output_words`）：按指针传的写法（`record_output`、`record_output_wait`）每次调用都会把记录放进本地内存。流的几何参数来自 `gpu_maps_c_record_geom(packed, record_bytes)`。设备哈希表：用 `gpu_maps_c_hash_open` 返回的地址和分片数先做一次 `gpu_maps_dev::hash_geom`（`make_hash_geom(base, max_entries, shards)`），然后用 `hash_slot`（值的地址，不存在时为 0）、`hash_insert`（BPF_NOEXIST）或 `hash_add`（累加，key 不存在时插入）。

### 宿主必须做的事

- **把库自己的 CUDA 工作分开**：库自己的 kernel 通过 `own_launch` 启动，不要把它们，以及 `own_sync_begin` 和 `own_sync_end` 之间的调用，当成应用的来计数或插桩。
- **报告应用的同步**：应用每次同步后，在应用的线程上调用库注册的监听函数（`set_app_sync_listener`）。交付和等待模式的冲刷都从这里开始。
- **阻塞调用之前先预等待**：在宿主的驱动钩子里，同步拷贝之前调用 `gpu_maps_c_prewait_stream`（传入拷贝所在的流），`cuMemFree`/`cuMemFreeHost` 之前调用 `gpu_maps_c_prewait_context`，往主机内存的异步拷贝之前调用 `gpu_maps_c_prewait_async_copy`。这类调用在返回前会挡住其他所有线程的 kernel 启动；不先等待的话，交付会卡在它后面，流就会被填满。
- **允许重入**：打开 map 时会回调宿主（比如 `at_exit`），所以宿主在打开操作外面持有的锁必须是可重入的。

确切的约定见 `capi/gpu_maps_c.h` 和 `host/gpu_maps_host.h`。部分符号名和环境变量名带有 `bpftime` 前缀。

## 记录流：丢弃还是等待

- **满了就丢**（默认，`gpu_maps_c_stream_open`）：发现流已满的记录被丢弃并计数；应用从不等待消费者。
- **满了就等**（`gpu_maps_c_stream_open_wait`）：这样的记录改进主机内存里的溢出通道，消费者跟不上时写入线程等待。如果消费者在等待上限（默认 1 秒）内没有任何进展，之后所有写入都改为丢弃（有计数），所以停掉的消费者不会把应用卡死。消费者跟得上时，不丢任何记录。

## 测试

`ctest` 运行全部测试（标签 `gpu`：需要 GPU 和 nvcc；`nvcc`：只需要 nvcc）。GitHub 上的工作流会在不带 CUDA 的环境和 CUDA 12.4 容器里各编一次（跑不需要 GPU 的测试，并用一个 C 项目和一个 CUDA 项目使用安装结果），打版本标签时把 x86_64 包附到 Release 上。

- `test/recwait/build_run.sh <build dir> [cases]`：等待模式。让相当于流容量 32 倍的记录经过溢出通道，每条都恰好送达一次（检查内容，也包括 36 个字的记录、用发射器文本生成的 PTX 写入者、按值传的记录）；消费者暂停（写入者等待，不丢）；消费者停止（超过上限后丢弃，应用正常结束）；同步后的半满轮次；关闭等待模式；以及一个去掉门铃的对照版本，必须被抓到。
- `test/device_forms/check.py`：nvcc 写法在每个线程上算出的位置，和发射器的 PTX 一致。
- `test/emit_golden/run.sh`：每个发射器在各分支下的输出文本，和固定样本比对。
- `test/device_hash/run.sh <build dir>`：哈希表的 nvcc 写法，也在 24 个寄存器的限制下跑：每个线程的 `hash_slot` 和同一线程里发射器的 PTX 一致（存在的 key 在分片行和单字行，不存在的 key 的槽为空或被占）；`hash_add` 的计数准确送到主机镜像；满表恰好接受 max_entries 个 key，其余计数。
- `test/no_leak/run.sh`：宿主有和库内部同名的全局名字（`u64`、`smid`、`MAGIC` 等）时，仍能和 `device/gpu_maps.cuh` 一起编译。

## 测量结果

Jetson Orin（集成显卡，sm_87），固定时钟。同一份探针代码，分别用工具自带的存储和 gpu-maps；每一行两者的输出都相同（同样的记录、计数或直方图）。

**llama.cpp，相对不插桩时的吞吐开销：**

| 工具（宿主） | 负载 | 工具自带存储 | gpu-maps |
|---|---|---:|---:|
| threadhist（bpftime，gpu_ext） | prefill | 24.8-25.0% | 0.7-0.8% |
| kernelretsnoop（bpftime，gpu_ext），每条记录 | prefill | 18.6% | 5.7-6.5% |
| gmem_bytes（Neutrino） | rope_norm，generation | 25.9-26.2% | 约 0% |
| program_progress（Neutrino） | rope_norm，generation | 61.7-62.5% | 1.2-1.4% |
| dmat（Neutrino） | rope_norm，generation | 32.0-32.2% | 2.0% |
| block_sched（Neutrino），每条记录 | mul_mat_vec_q，generation | 62% | 36% |
| instr_count（NVBit） | rope_norm，generation | 63.1-63.2% | 53.2-53.4% |
| instr_count（NVBit） | rope_norm，prefill | 96.4% | 75.1-75.4% |
| mem_trace（NVBit） | rope_norm，generation | 10.0-10.3% | 9.2-9.9% |
| mem_trace（NVBit） | rope_norm，prefill | 23.3-24.2% | 24.3-24.5% |

在 NVBit 上，大部分开销来自 NVBit 本身：一个空的插桩调用在 generation 中就占 51.9-52.0%，在 prefill 中占 73.8-73.9%。

**记录类工具在其他负载上**（6 次的中位数；区段时间，越低越好；generation 为每秒 token 数，越高越好）：

| 工具（宿主） | 负载 | 不插桩 | 工具自带存储 | gpu-maps |
|---|---|---:|---:|---:|
| block_sched（Neutrino） | Rodinia hotspot | 1,708 ms | 2,642 ms | 2,073 ms |
| | Rodinia lud | 56 ms | 608 ms | 572 ms |
| | FAISS IVF | 1,071 ms | 1,107 ms | 1,066 ms |
| block_sched（NVBit） | Rodinia hotspot | 1,711 ms | 5,977 ms | 6,131 ms |
| | Rodinia lud | 56 ms | 1,208 ms | 1,251 ms |
| | FAISS IVF | 1,071 ms | 1,352 ms | 1,359 ms |
| | llama.cpp generation | 61.5 t/s | 8.36 t/s | 8.30 t/s |
| kernelretsnoop（bpftime） | CUTLASS fp16 GEMM | 1,046 ms | 1,081 ms | 1,055 ms |
| | Rodinia hotspot | 1,714 ms | 无法创建 | 1,893 ms |
| | FAISS IVF | 1,071 ms | 无法创建 | 1,166 ms |
| mem_trace（NVBit），80 GB 的跟踪 | llama.cpp generation | 1.32 t/s（空调用） | 0.184 t/s | 0.239 t/s，等待模式，无丢失 |

唯一没有被 gpu-maps 超过的是 NVBit 自带的通道：mem_trace 在 generation 中持平，在 prefill 中贵 0.4-1.4%；block_sched 在 hotspot 和 lud 上慢 2.6-3.6%，在 FAISS IVF 和 generation 上持平。

## 状态

研究原型。只支持 NVIDIA GPU，只在一块集成显卡（Jetson Orin）上测量过；接口可能变化。设备哈希表在这里只支持单进程，不支持在 GPU 上删除。

## 许可证

MIT（见 `LICENSE`）。等待模式的溢出协议沿用 NVBit 的通道（`core/utils/channel.hpp`，BSD-3-Clause，NVIDIA）。
