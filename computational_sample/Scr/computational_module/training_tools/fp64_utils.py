"""Small helpers for running evaluation scripts with FP64 graph inputs."""

import torch


FP64 = torch.float64


def set_fp64_default() -> None:
    """Use FP64 for floating tensors created without an explicit dtype."""
    torch.set_default_dtype(FP64)


def cast_floating_tensors_(data, dtype: torch.dtype = FP64):
    """Cast floating tensors in a PyG Data/Batch object, preserving indices."""
    apply = getattr(data, "apply", None)
    if callable(apply):
        apply(
            lambda value: value.to(dtype=dtype)
            if torch.is_tensor(value) and value.is_floating_point()
            else value
        )
        if isinstance(getattr(data, "dtype", None), torch.dtype):
            data.dtype = dtype
        return data

    keys = getattr(data, "keys", None)
    keys = keys() if callable(keys) else ()
    for key in keys:
        value = getattr(data, key, None)
        if torch.is_tensor(value) and value.is_floating_point():
            setattr(data, key, value.to(dtype=dtype))
    if isinstance(getattr(data, "dtype", None), torch.dtype):
        data.dtype = dtype
    return data
