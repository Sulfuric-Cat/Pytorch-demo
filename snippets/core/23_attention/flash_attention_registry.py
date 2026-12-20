"""The flash-attention implementation registry

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from torch.nn import attention


def flash_attention_registry() -> dict[str, Any]:
    """Swap which flash-attention kernels sit behind SDPA's FLASH_ATTENTION backend.

    Provider libraries (FlashAttention 3 and 4 are pre-registered) register a
    function that installs their CUDA kernels into the dispatcher; users opt in
    with `activate_flash_attention_impl` and go back to the built-in FA2 with
    `restore_flash_attention_impl`. Activating a real implementation swaps
    kernels for the whole process, so here only a toy one is activated.
    """
    registry_before = attention.list_flash_attention_impls()
    current_before = attention.current_flash_attention_impl()
    # Where the pre-registered implementations would be imported from (read from
    # torch/nn/attention/_fa3.py and _fa4.py); both need CUDA and a separate install.
    providers = {"FA3": "flash_attn_interface", "FA4": "flash_attn.cute.interface"}

    def installed(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            return False

    calls: list[str] = []

    class ToyHandle:
        """What a provider returns: the registry keeps it and calls remove() on restore."""

        def remove(self) -> None:
            calls.append("handle.remove()")

    def register_toy() -> ToyHandle:
        # A real provider would call torch.library here to replace the aten flash
        # kernels for CUDA. The toy only records that it was called.
        calls.append("register_fn()")
        return ToyHandle()

    name = "TourToy"
    attention.register_flash_attention_impl(name, register_fn=register_toy)
    try:
        listed = attention.list_flash_attention_impls()
        attention.activate_flash_attention_impl(name)
        active = attention.current_flash_attention_impl()
        attention.restore_flash_attention_impl()
        after_restore = attention.current_flash_attention_impl()
        try:
            attention.activate_flash_attention_impl("NoSuchImpl")
            unknown = "accepted"
        except ValueError as err:
            unknown = str(err)
    finally:
        # Registration has no public undo; drop the toy from the private table so
        # the process looks exactly as before.
        from torch.nn.attention import _registry

        _registry._FLASH_ATTENTION_IMPLS.pop(name, None)
    return {
        "list_flash_attention_impls()": registry_before,
        "current_flash_attention_impl() (None = built-in FA2)": current_before,
        "provider packages installed": {k: installed(m) for k, m in providers.items()},
        "after registering the toy": listed,
        "current after activate": active,
        "what the registry called": calls,
        "current after restore": after_restore,
        "activating an unknown name": unknown,
        "registry after cleanup": attention.list_flash_attention_impls(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(flash_attention_registry())
