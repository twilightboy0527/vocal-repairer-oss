from __future__ import annotations

import json
import os
import socket
import sys
import time


def _emit(mode: str, status: str, **details: object) -> None:
    print(json.dumps({"mode": mode, "status": status, **details}, sort_keys=True))


def _deny_network() -> None:
    def guard(event: str, _arguments: tuple[object, ...]) -> None:
        if event.startswith("socket."):
            raise PermissionError("isolated runtime denies network")

    sys.addaudithook(guard)


def _approval_is_denied() -> bool:
    return (
        os.environ.get("VOCAL_REPAIRER_CHECKPOINT_LOADING_PERMITTED") == "0"
        and os.environ.get("VOCAL_REPAIRER_PRODUCTION_APPROVED") == "0"
        and os.environ.get("VOCAL_REPAIRER_LOAD_AUTHORITY") == "DENIED"
    )


def _cuda(mode: str) -> int:
    _deny_network()
    import torch
    import torchaudio

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        _emit(mode, "DEVICE_UNAVAILABLE", requested_device="cuda:0")
        return 42
    index = 0
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    properties = torch.cuda.get_device_properties(index)
    _emit(
        mode,
        "PASS",
        requested_device="cuda:0",
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
        torchaudio_version=torchaudio.__version__,
        torch_cuda_version=torch.version.cuda,
        cuda_available=True,
        device_count=torch.cuda.device_count(),
        device_name=torch.cuda.get_device_name(index),
        device_capability=list(torch.cuda.get_device_capability(index)),
        device_total_bytes=properties.total_memory,
        memory_allocated_bytes=torch.cuda.memory_allocated(index),
        memory_reserved_bytes=torch.cuda.memory_reserved(index),
        memory_free_bytes=free_bytes,
        memory_total_bytes=total_bytes,
    )
    return 0


def _dependency_import(mode: str) -> int:
    _deny_network()
    import faiss
    import librosa
    import numpy
    import onnxruntime
    import parselmouth
    import scipy
    import sklearn
    import soundfile
    import torch
    import torchaudio
    import transformers

    imported = (
        faiss,
        librosa,
        numpy,
        onnxruntime,
        parselmouth,
        scipy,
        sklearn,
        soundfile,
        torch,
        torchaudio,
        transformers,
    )
    _emit(mode, "PASS", imported_count=len(imported), network="denied")
    return 0


def _preload_denied(mode: str) -> int:
    if not _approval_is_denied():
        _emit(mode, "MODEL_LOADING_BLOCKED", policy_mismatch=True, torch_imported="torch" in sys.modules)
        return 43
    _emit(mode, "MODEL_LOADING_BLOCKED", policy_mismatch=False, torch_imported="torch" in sys.modules)
    return 43


def _network_denied(mode: str) -> int:
    _deny_network()
    try:
        socket.socket()
    except PermissionError:
        _emit(mode, "NETWORK_DENIED")
        return 0
    _emit(mode, "MODEL_LOADING_BLOCKED", network_guard_failed=True)
    return 43


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        return 64
    mode = argv[0]
    if mode == "cuda":
        return _cuda(mode)
    if mode == "dependency_import":
        return _dependency_import(mode)
    if mode == "preload_denied":
        return _preload_denied(mode)
    if mode == "network_denied":
        return _network_denied(mode)
    if mode == "process_hold":
        time.sleep(60)
        return 0
    return 64


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
