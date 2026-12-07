import os
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parent
MSCCLPP_HOME = Path(os.environ.get("MSCCLPP_HOME", "/root/Projects/mscclpp"))
CE_BUILD = Path(os.environ.get("CE_BUILD", REPOSITORY_ROOT / "build"))


if CUDA_HOME is None:
    raise RuntimeError("CUDA_HOME could not be resolved by torch.utils.cpp_extension")

extension = CUDAExtension(
    name="torch_collectives._C",
    sources=[
        str(PACKAGE_ROOT / "csrc" / "bindings.cpp"),
        str(PACKAGE_ROOT / "csrc" / "ce_bindings.cpp"),
        str(PACKAGE_ROOT / "csrc" / "mscclpp_bindings.cpp"),
        str(PACKAGE_ROOT / "csrc" / "mscclpp_runtime.cpp"),
        str(PACKAGE_ROOT / "csrc" / "mscclpp_kernels.cu"),
    ],
    include_dirs=[
        str(MSCCLPP_HOME / "include"),
        str(MSCCLPP_HOME / "build" / "include"),
        str(REPOSITORY_ROOT / "include"),
        "/usr/local/include",
    ],
    library_dirs=[
        str(MSCCLPP_HOME / "build" / "lib"),
        "/usr/local/lib",
    ],
    runtime_library_dirs=[str(MSCCLPP_HOME / "build" / "lib")],
    libraries=["cuda", "pthread", "mpi", "mscclpp"],
    extra_objects=[str(CE_BUILD / "libce_runtime.a")],
    extra_compile_args={
        "cxx": ["-O3"],
        "nvcc": ["-O3", "--maxrregcount=96", "-lineinfo"],
    },
)

setup(
    name="dma-torch-collectives",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
)
