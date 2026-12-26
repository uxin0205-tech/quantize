"""Reusable fixed-batch CUDA graphs for the S16 and M04 integer deployment paths.

Keep the graph and its model alive. Allocate one instance per stream and shape.
All input, weight and output tensors must live on the same CUDA device.
"""

import threading
from contextlib import nullcontext

import torch
from torch.overrides import TorchFunctionMode


class Constants(TorchFunctionMode):
    """Allocate the small, fixed integer coordinate limits before capture."""

    def __init__(self):
        super().__init__()
        self.frozen = False
        self.values = {}
        self.used = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.tensor:
            return func(*args, **kwargs)
        if (
            len(args) != 1
            or not isinstance(args[0], (list, tuple))
            or not all(type(x) is int for x in args[0])
            or kwargs.keys() != {"device", "dtype"}
            or kwargs["dtype"] not in {torch.int16, torch.int32, torch.int64}
            or torch.device(kwargs["device"]).type != "cuda"
        ):
            raise TypeError("Unexpected host value during graph creation")
        key = (tuple(args[0]), torch.device(kwargs["device"]), kwargs["dtype"])
        if self.frozen:
            if key not in self.values:
                raise ValueError("Changed coordinate limit")
            self.used.add(key)
        elif key not in self.values:
            self.values[key] = func(*args, **kwargs)
        return self.values[key]


class Replay:
    """Capture once, then replay using fresh RGB data. Returned tensors are owned by the caller.

    The model's scan totals are preserved across capture. Each replay advances them
    once. A different input batch size requires another instance.
    """

    @torch.inference_mode()
    def __init__(self, model, sample, *, audit=nullcontext):
        if not (
            sample.is_cuda
            and sample.dtype == torch.uint8
            and sample.ndim == 4
            and sample.shape[1] == 3
            and sample.shape[0] > 0
        ):
            raise ValueError("Expected a non-empty NCHW CUDA RGB byte batch")
        if sample.device.index != torch.cuda.current_device():
            raise ValueError("Select the model device before capturing")
        self.owner = threading.get_ident()
        self.model = model
        self.stream = torch.cuda.current_stream(sample.device)
        self.rgb = sample.contiguous().clone()
        self.constants = Constants()
        stats = getattr(model, "counts", None)
        original = stats.clone() if stats is not None else None
        capture_stream = torch.cuda.Stream(device=sample.device)
        capture_stream.wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(capture_stream), self.constants:
                for _ in range(3):
                    model(self.rgb)
            capture_stream.synchronize()
            self.constants.frozen = True
            with (
                torch.cuda.graph(self.graph, stream=capture_stream),
                self.constants,
                audit(),
            ):
                self.result = model(self.rgb)
            if self.constants.used != self.constants.values.keys():
                raise ValueError("Changed graph constants")
            if (
                not isinstance(self.result, dict)
                or not self.result
                or any(
                    t.device != sample.device
                    or t.dtype
                    not in {
                        torch.int8,
                        torch.uint8,
                        torch.int16,
                        torch.int32,
                        torch.int64,
                        torch.bool,
                    }
                    for t in self.result.values()
                )
            ):
                raise ValueError("Unexpected output type")
        finally:
            self.stream.wait_stream(capture_stream)
            if original is not None:
                stats.copy_(original)

    @torch.inference_mode()
    def __call__(self, x):
        if (
            x.device != self.rgb.device
            or x.shape != self.rgb.shape
            or x.dtype != self.rgb.dtype
        ):
            raise ValueError("Graph device, batch, dimensions and dtype must match")
        if (
            threading.get_ident() != self.owner
            or x.device.index != torch.cuda.current_device()
            or torch.cuda.current_stream(x.device) != self.stream
        ):
            raise RuntimeError(
                "Use the calling thread, CUDA device and stream that created the graph"
            )
        self.rgb.copy_(x)
        self.graph.replay()
        # Never return views into the next replay's output storage.
        return {k: t.clone() for k, t in self.result.items()}
