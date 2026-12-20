"""What a build needs on each platform

From torch-tour core/50, C++ extensions. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t50_cpp_extension.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys


def platform_requirements() -> list[dict[str, str]]:
    """The pieces outside Python that a C++ extension build depends on."""
    # Other Unix systems behave like Linux here, hence the fallback.
    here = {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux")
    rows = [
        {
            "platform": "Linux",
            "compiler": "g++ or clang++ with C++20 support (CXX overrides the choice)",
            "build tool": "ninja for load/load_inline (pip install ninja)",
            "notes": "the default; the ABI check expects gcc-compatible compilers",
        },
        {
            "platform": "Windows",
            "compiler": "MSVC cl.exe from Visual Studio Build Tools (C++ workload)",
            "build tool": "ninja",
            "notes": "cl.exe is on PATH only in a Developer PowerShell or after vcvars64.bat; "
            "a loaded .pyd cannot be deleted until the process exits",
        },
        {
            "platform": "macOS",
            "compiler": "clang++ from the Xcode command line tools",
            "build tool": "ninja",
            "notes": "no CUDA; Metal kernels need Objective-C++ (.mm) sources",
        },
        {
            "platform": "any, with CUDA",
            "compiler": "the host compiler above plus nvcc from the CUDA toolkit",
            "build tool": "ninja",
            "notes": "CUDA_HOME locates the toolkit; TORCH_CUDA_ARCH_LIST picks GPU targets",
        },
    ]
    # Mark the row that applies, so the table answers "what do I need here?".
    for row in rows:
        row["this machine"] = "yes" if row["platform"] == here else ""
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(platform_requirements())
