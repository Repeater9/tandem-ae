# Tandem artifact evaluation

Run the bundled plans to compare Tandem and NCCL on a single A800 node.

## Set up the node

Use Linux, peer-accessible A800 GPUs, a compatible NVIDIA driver, CUDA 12.8 with CUPTI, a C++17 compiler, CMake, GNU Make, Python 3.10+, and Open MPI. The Python commands use the standard library.

```sh
git clone --recurse-submodules https://github.com/Repeater9/tandem-ae
cd tandem-ae
export CUDA_HOME=/usr/local/cuda-12.8  # adjust to your toolkit
export CUDA_ARCH=80
export PATH="$CUDA_HOME/bin:$PATH"
```

For a release archive, start at its root and set the same CUDA variables. Run the remaining commands in this shell.

**Open MPI on Ubuntu 22.04**

```sh
sudo apt update
sudo apt install openmpi-bin libopenmpi-dev
unset MPI_HOME
mpi_prefix="/usr/lib/$(gcc -print-multiarch)/openmpi"
mpirun --version
```

**NCCL baseline** — Build the pinned, unmodified `v2.30.7-1`, or set `NCCL_HOME` to an existing installation of that version.

```sh
export NCCL_HOME="$PWD/build/deps/nccl"
cuda_target="$CUDA_HOME/targets/$(uname -m)-linux"
if [ -f "$cuda_target/include/cuda_runtime.h" ]; then
    cuda_inc="$cuda_target/include"
    cuda_lib="$cuda_target/lib"
else
    cuda_inc="$CUDA_HOME/include"
    cuda_lib="$CUDA_HOME/lib64"
fi
make -C third_party/nccl -j4 install BUILDDIR="$PWD/build/nccl-objects" \
    PREFIX="$NCCL_HOME" CUDA_INC="$cuda_inc" CUDA_LIB="$cuda_lib" \
    NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80"
```

<details>
<summary>Optional GDRCopy v2.5.2 setup</summary>

Tandem uses GDRCopy when every rank can pin and map GPU memory. Otherwise it uses mapped host memory, the backend used for the bundled cost profile. Building the module requires headers for the running kernel and matching NVIDIA driver sources. Loading it requires host administrator access.

```sh
export GDRCOPY_HOME="$PWD/build/deps/gdrcopy"
mkdir -p build/gdrcopy-src
cp -R third_party/gdrcopy/* build/gdrcopy-src/
make -C build/gdrcopy-src driver lib_install prefix="$GDRCOPY_HOME" CUDA="$CUDA_HOME"
(cd build/gdrcopy-src && sudo ./insmod.sh)
export CMAKE_PREFIX_PATH="$GDRCOPY_HOME${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$GDRCOPY_HOME/lib:$LD_LIBRARY_PATH"
```

</details>

## Build Tandem

```sh
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCUDA_HOME="$CUDA_HOME" -DMPI_HOME="$mpi_prefix" -DNCCL_HOME="$NCCL_HOME"
cmake --build build -j4
```

## Check correctness on two GPUs

Run both checks. Continue when each prints `PASS`.

```sh
unset CE_TEST_SHARED_DEVICE
export CE_EXECUTOR_FIFO_SLOT_BYTES=1048576 CE_EXECUTOR_SCRATCH_BYTES=1048576
mpi_root_flag=
if [ "$(id -u)" = 0 ]; then mpi_root_flag=--allow-run-as-root; fi
mpirun $mpi_root_flag -np 2 build/ce_allreduce1_test \
    artifacts/correctness/allreduce1_np2.json 1048576 2
mpirun $mpi_root_flag -np 2 build/ce_local_reduce_scatter_test \
    artifacts/correctness/local_reduce_scatter_np2.json 1048576 2
```

## Run Figures 6 and 7

Choose the command for your visible GPU count and figure. Each command launches one MPI rank per GPU.

```sh
python3 -m evaluation --ranks 2 --figure 6 --output results/np2/figure6.csv
python3 -m evaluation --ranks 4 --figure 6 --output results/np4/figure6.csv
python3 -m evaluation --ranks 8 --figure 6 --output results/np8/figure6.csv
python3 -m evaluation --ranks 8 --figure 7 --output results/np8/figure7.csv
```

The CSV reports mean latency (µs) and bus bandwidth (GiB/s) for Tandem and NCCL after 10 warmups and 100 timed iterations. Figure 6 produces 22 rows at the predicted best SM allocation for each collective and size. Figure 7 produces 162 rows across SM allocations.

## Optional: regenerate the profile or plans

The bundled plans are ready to run. To replace the shared cost profile, run `python3 -m profiler` with two visible GPUs and access to `/dev/nvidiactl`. It writes `artifacts/cost_profile/`. [Measurement details](profiler/README.md)

To regenerate plans from the current profile, choose the target rank count. Search runs on the CPU and replaces `artifacts/plans/np<N>/` on success. [Search configuration](orchestrator/configs/paper.json)

```sh
python3 -m orchestrator --nranks 2
python3 -m orchestrator --nranks 4
python3 -m orchestrator --nranks 8
```
