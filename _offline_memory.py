"""Preflight additional working memory used by an offline custom node."""

import torch

from comfy import memory_management, model_management


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


class MemoryBudgetExceeded(RuntimeError):
    """The additional working set does not fit the device budget."""


def check_allocation(required_bytes, device, operation):
    if required_bytes <= 0:
        return
    target = torch.get_default_device() if device is None else torch.device(device)
    if target.type == "cpu":
        memory_management.check_cpu_allocation(required_bytes, target, operation)
        return
    if target.type == "meta":
        return
    if target.type == "mps":
        memory_management.check_cpu_allocation(required_bytes, torch.device("cpu"), operation)
        if not hasattr(torch.mps, "recommended_max_memory"):
            return
        available = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    else:
        available = model_management.get_free_memory(target)
    available = max(0, int(available))
    # Leave capacity for allocator rounding and neighboring operations. This
    # observation does not reserve memory or replace the model's own budget.
    budget = available - available // 10
    if required_bytes > budget:
        raise MemoryBudgetExceeded(
            f"{operation} needs {required_bytes / 2**20:.1f} MiB of additional memory on "
            f"{target}, but the available budget is {budget / 2**20:.1f} MiB. "
            "Reduce the dimensions, batch size, or tile size and try again."
        )
