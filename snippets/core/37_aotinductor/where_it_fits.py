"""Where AOTInductor fits

From torch-tour core/37, AOTInductor. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t37_aotinductor.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations


def where_it_fits() -> list[dict[str, str]]:
    """torch.compile, AOTInductor, ONNX and torch.nativert side by side."""
    return [
        {
            "question": "When is code generated?",
            "torch.compile": "at the first call, in the running process",
            "AOTInductor": "once, ahead of time (aoti_compile_and_package)",
            "ONNX export": "never: a runtime interprets or compiles the graph",
        },
        {
            "question": "Input",
            "torch.compile": "a Python function or module",
            "AOTInductor": "an ExportedProgram (torch.export)",
            "ONNX export": "a module or an ExportedProgram",
        },
        {
            "question": "Output",
            "torch.compile": "a faster callable, kept in memory and in a cache",
            "AOTInductor": "a .pt2 zip with a shared library and metadata",
            "ONNX export": "an .onnx file (core/36)",
        },
        {
            "question": "Graph breaks / untraceable code",
            "torch.compile": "fall back to Python",
            "AOTInductor": "not allowed: export must succeed first",
            "ONNX export": "not allowed: export must succeed first",
        },
        {
            "question": "Needs at run time",
            "torch.compile": "Python, the model's source, a C++ compiler (CPU) or Triton (GPU)",
            "AOTInductor": "torch or libtorch (C++), no compiler, no model code",
            "ONNX export": "an ONNX runtime, no torch",
        },
        {
            "question": "Portable across",
            "torch.compile": "nothing: recompiles on each machine",
            "AOTInductor": "only the platform it was built for (get_metadata() records OS, "
            "machine, CPU ISA or GPU)",
            "ONNX export": "any platform with a runtime for the opset",
        },
        {
            "question": "torch.nativert",
            # The 2.15 page has a "torch.nativert.backends" heading and nothing
            # under it; the installed package holds only private modules.
            "torch.compile": "",
            "AOTInductor": "The 2.15 torch.nativert docs page documents no Python API, so "
            "this topic does not use it.",
            "ONNX export": "",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(where_it_fits())
