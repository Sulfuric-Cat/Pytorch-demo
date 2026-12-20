"""Ahead of time: setup.py with CppExtension and BuildExtension

From torch-tour core/50, C++ extensions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t50_cpp_extension.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, SyclExtension


def setup_py_route() -> dict[str, Any]:
    """Construct the objects a setup.py passes to setuptools, without building.

    The JIT route compiles on the user's machine at first use; the setup.py
    route compiles once when the package is built and ships the binary, so
    users need no compiler at all.
    """
    extension = CppExtension(
        name="tour_ext",
        sources=["tour_ext.cpp"],
        extra_compile_args={"cxx": ["-O2"]},
    )
    out: dict[str, Any] = {
        "CppExtension type": f"{type(extension).__module__}.{type(extension).__name__}",
        # CppExtension only pre-fills the torch include and library paths and
        # the libraries to link: it is a normal setuptools Extension.
        "language": extension.language,
        "libraries": extension.libraries,
        "include_dirs": extension.include_dirs,
        "library_dirs": extension.library_dirs,
    }
    # CUDAExtension and SyclExtension look for their toolkits as soon as they
    # are constructed, so on a machine without them they fail right here.
    for name, factory, sources in (
        ("CUDAExtension", CUDAExtension, ["tour_ext.cpp", "tour_kernel.cu"]),
        ("SyclExtension", SyclExtension, ["tour_ext.cpp", "tour_kernel.sycl"]),
    ):
        try:
            other = factory(name="tour_gpu", sources=sources)
            out[name] = f"constructed; libraries {other.libraries}"
        except (OSError, RuntimeError) as err:
            out[name] = f"{type(err).__name__}: {str(err).splitlines()[0][:120]}"
    # BuildExtension is a build_ext command class; with_options returns a
    # subclass with different defaults, e.g. without ninja.
    without_ninja = BuildExtension.with_options(use_ninja=False)
    out["BuildExtension is a"] = BuildExtension.__mro__[1].__name__
    out["with_options(use_ninja=False)"] = without_ninja.__name__
    out["setup.py"] = (
        "from setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CppExtension\n\n"
        "setup(\n"
        '    name="tour_ext",\n'
        '    ext_modules=[CppExtension("tour_ext", ["tour_ext.cpp"])],\n'
        '    cmdclass={"build_ext": BuildExtension},\n'
        ")"
    )
    # torch must be importable while setup.py runs, so it belongs in the
    # build requirements, and the wheel is tied to that torch version.
    out["pyproject.toml"] = '[build-system]\nrequires = ["setuptools", "torch"]'
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(setup_py_route())
