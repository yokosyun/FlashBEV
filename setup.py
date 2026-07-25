import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

import torch


def make_cuda_ext(name, module, sources, extra_args=[]):
    define_macros = []
    extra_compile_args = {"cxx": [] + extra_args}

    if torch.cuda.is_available() or os.getenv("FORCE_CUDA", "0") == "1":
        define_macros += [("WITH_CUDA", None)]
        extra_compile_args["nvcc"] = extra_args + [
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]
    else:
        raise EnvironmentError("CUDA is required to compile FlashBEV!")

    # Source paths are relative to the package dir (module/), e.g. flashbev/src/...
    source_paths = []
    for source in sources:
        if os.path.isabs(source):
            source_paths.append(source)
        else:
            source_paths.append(os.path.join(*module.split("."), source))

    return CUDAExtension(
        name="{}.{}".format(module, name),
        sources=source_paths,
        define_macros=define_macros,
        extra_compile_args=extra_compile_args,
    )


if __name__ == "__main__":
    # Package metadata (name, version, deps, ...) lives in pyproject.toml [project].
    # setup.py only declares the CUDA extension and package discovery.
    setup(
        packages=find_packages(include=["flashbev", "flashbev.*"]),
        include_package_data=True,
        ext_modules=[
            make_cuda_ext(
                name="_ext",
                module="flashbev",
                sources=[
                    "src/flash_bevpool.cpp",
                    "src/flash_bevpool_cuda.cu",
                    "src/flash_bevpool_sca_cuda.cu",
                ],
            ),
        ],
        cmdclass={"build_ext": BuildExtension},
        zip_safe=False,
    )
