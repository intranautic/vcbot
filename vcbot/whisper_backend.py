"""Local WhisperStreaming inference and CUDA memory accounting."""

import ctypes
import logging
import os
import sys
from importlib.metadata import PackageNotFoundError, files
from types import SimpleNamespace

import ctranslate2
from faster_whisper import WhisperModel, available_models

from . import config
from .vendor.whisper_streaming.whisper_online import FasterWhisperASR, OnlineASRProcessor

log = logging.getLogger(__name__)

__all__ = [
    "StreamingTranscriber",
    "WhisperBackendError",
    "WhisperMemoryError",
    "available_models",  # re-exported from faster_whisper for the CLI and commands
    "cuda_memory_budget",
    "model_vram_bytes",
    "whisper_load",
]


class _SkipWhisperChunkLog(logging.Filter):
    """Drop faster-whisper's per-chunk duration line, which repeats on every inference."""

    def filter(self, record):
        return not record.getMessage().startswith("Processing audio with duration")

GIB = 1024**3
# Retain the conservative per-instance admission estimates, in GiB.
WHISPER_VRAM_GIB = {"tiny": 1, "base": 1, "small": 1, "medium": 2, "large": 3, "turbo": 2}


class WhisperBackendError(RuntimeError):
    pass


class WhisperMemoryError(WhisperBackendError):
    pass


def model_vram_bytes(name):
    family = name.removeprefix("distil-").split(".", 1)[0].split("-", 1)[0]
    if name.endswith("turbo"):
        family = "turbo"
    return WHISPER_VRAM_GIB.get(family, max(WHISPER_VRAM_GIB.values())) * GIB


def _cuda_result(driver, result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise WhisperMemoryError(f"Could not query CUDA memory ({status.name}). Check the NVIDIA driver.")
    return values


class CudaMemoryBudget:
    def __init__(self, percent):
        from cuda.bindings import driver

        self.driver = driver
        self.device = "cuda:0"  # CTranslate2's first visible GPU.
        self.percent = percent
        _cuda_result(driver, driver.cuInit(0))
        self._device, = _cuda_result(driver, driver.cuDeviceGet(0))

    def _allocator_usage(self):
        driver = self.driver
        status, pool = driver.cuDeviceGetMemPool(self._device)
        if status == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
            return 0, 0  # Count all current device usage conservatively.
        _cuda_result(driver, (status, pool))
        attr = driver.CUmemPool_attribute
        used, = _cuda_result(driver, driver.cuMemPoolGetAttribute(pool, attr.CU_MEMPOOL_ATTR_USED_MEM_CURRENT))
        reserved, = _cuda_result(driver, driver.cuMemPoolGetAttribute(pool, attr.CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT))
        return int(used), int(reserved)

    def allows(self, estimated_bytes):
        driver = self.driver
        context, = _cuda_result(driver, driver.cuDevicePrimaryCtxRetain(self._device))
        try:
            _cuda_result(driver, driver.cuCtxPushCurrent(context))
            try:
                free, total = _cuda_result(driver, driver.cuMemGetInfo())
                allocated, reserved = self._allocator_usage()
            finally:
                _cuda_result(driver, driver.cuCtxPopCurrent())
        finally:
            _cuda_result(driver, driver.cuDevicePrimaryCtxRelease(self._device))
        # CTranslate2 uses the CUDA async allocator by default. Subtract its
        # reclaimable pool reservation but account for allocations outside it.
        other_usage = max(0, total - free - reserved)
        return (other_usage + max(allocated, estimated_bytes)) * 100 <= total * self.percent

    def error(self, name):
        return WhisperMemoryError(
            f"Whisper `{name}` does not fit within the {self.percent}% CUDA VRAM budget. "
            "Try a smaller model or free GPU memory."
        )


def cuda_memory_budget():
    settings = config.settings
    if settings.whisper_backend == "cpu":
        return None
    if not ctranslate2.get_cuda_device_count():
        if settings.whisper_backend == "cuda":
            raise WhisperBackendError(
                "CUDA transcription was requested, but CTranslate2 sees no CUDA GPU. "
                "Check the driver and CUDA_VISIBLE_DEVICES, or use --whisper-backend cpu."
            )
        return None
    _check_cuda_libraries()
    return CudaMemoryBudget(settings.whisper_vram_percent)


def _check_cuda_libraries():
    # CTranslate2 can discover a GPU before checking the libraries it loads
    # during inference. Catch missing libraries before accepting a recording.
    if sys.platform == "win32":
        libraries = (
            ("cublas64_12.dll", "nvidia-cublas-cu12"),
            ("cudnn64_9.dll", "nvidia-cudnn-cu12"),
            ("cudnn_ops64_9.dll", "nvidia-cudnn-cu12"),
        )
    else:
        libraries = (
            ("libcublas.so.12", "nvidia-cublas-cu12"),
            ("libcudnn.so.9", "nvidia-cudnn-cu12"),
            ("libcudnn_ops.so.9", "nvidia-cudnn-cu12"),
        )
    for library, package in libraries:
        _load_cuda_library(library, package)


def _load_cuda_library(library, package):
    """Load one CUDA library, preferring the copy an NVIDIA wheel provides.

    Wheel DLLs are not on PATH, and a CUDA toolkit on PATH can shadow them
    with an older version, so make the wheel's directory searchable first.
    """
    if sys.platform == "win32":
        _add_windows_dll_directory(package, library)
        path = _wheel_library_path(package, library)
        attempts = [(library, {})]
        if path is not None:
            attempts.append((str(path), {}))
        # A toolkit install only exposes the DLLs on PATH, which the default
        # loader flags ignore, so fall back to the plain loader.
        attempts.append((library, {"winmode": 0}))
    else:
        attempts = [(library, {})]
        path = _wheel_library_path(package, library)
        if path is not None:
            # Preload by absolute path so CTranslate2 can subsequently open
            # the same library by SONAME without LD_LIBRARY_PATH.
            attempts.append((str(path), {"mode": ctypes.RTLD_GLOBAL}))
    error = None
    for name, options in attempts:
        try:
            ctypes.CDLL(name, **options)
            return
        except OSError as caught:
            error = caught
    raise WhisperBackendError(
        f"Could not load `{library}` ({error}). Install CUDA 12 cuBLAS and cuDNN 9 "
        "as described in the README, or start with --whisper-backend cpu."
    ) from error


# The loader drops a directory registered with os.add_dll_directory when its
# handle is closed, so keep the handles alive for the process lifetime.
_windows_dll_directories = {}


def _add_windows_dll_directory(package, library):
    path = _wheel_library_path(package, library)
    if path is None or path.parent in _windows_dll_directories:
        return
    _windows_dll_directories[path.parent] = os.add_dll_directory(str(path.parent))


def _wheel_library_path(package, library):
    try:
        installed_files = files(package) or ()
    except PackageNotFoundError:
        return None
    return next((entry.locate() for entry in installed_files if entry.name == library), None)


def _cpu_threads():
    """Split the CPU budget across the Whisper instances that can run at once.

    CTranslate2 interprets ``cpu_threads=0`` as a machine-wide default, so every
    loaded instance would claim the whole machine and they would oversubscribe
    each other once more than one runs at a time.
    """
    total = config.worker_count()
    streams = min(config.settings.whisper_streams or 2, total)
    return max(1, total // max(1, streams))


class LocalWhisperASR(FasterWhisperASR):
    def __init__(self, name, device, language=None):
        self.device = device
        lang = config.settings.whisper_language if language is None else language
        super().__init__(lang, modelsize=name)

    def load_model(self, modelsize=None, cache_dir=None, model_dir=None):
        if self.device == "cpu":
            return WhisperModel(
                model_dir or modelsize, device="cpu", compute_type="int8",
                cpu_threads=_cpu_threads(), download_root=cache_dir,
            )
        return super().load_model(modelsize, cache_dir, model_dir)

    def transcribe(self, audio, init_prompt="", language=None):
        # Each pass re-transcribes the whole retained buffer and later passes
        # overwrite it, so greedy decoding is enough here and several times
        # cheaper than the upstream beam of 5.
        lang = self.original_language if language is None else (None if language == "auto" else language)
        segments, _ = self.model.transcribe(
            audio,
            language=lang,
            initial_prompt=init_prompt,
            beam_size=1,
            word_timestamps=True,
            condition_on_previous_text=True,
            **self.transcribe_kargs,
        )
        return list(segments)


def whisper_load(name, device, language=None):
    log.info("Loading WhisperStreaming model %s", name)
    try:
        return LocalWhisperASR(name, device, language=language)
    except RuntimeError as error:
        if device.startswith("cuda") and "out of memory" in str(error).lower():
            raise WhisperMemoryError(
                f"CUDA ran out of memory loading Whisper `{name}`. Try a smaller model."
            ) from error
        raise


class StreamingTranscriber:
    """Retain a speaker's hypotheses without retaining a pooled model."""

    # The processor only needs the separator when flushing pending words.
    _unbound = SimpleNamespace(sep=FasterWhisperASR.sep)
    _max_samples = 30 * OnlineASRProcessor.SAMPLING_RATE

    def __init__(self, language=None, vad=None):
        self.language = config.normalize_whisper_language(
            config.settings.whisper_language if language is None else language
        )
        self.vad = config.settings.whisper_vad if vad is None else vad
        self._online = OnlineASRProcessor(self._unbound)

    def push(self, asr, audio):
        output = []
        # Upstream normally trims confirmed segments around 15 seconds.
        # Bound the window even when it cannot find an agreed segment.
        if self._online.buffered_samples + audio.size > self._max_samples:
            output.append(self.finish())
        previous_language = getattr(asr, "original_language", None)
        asr.original_language = None if self.language == "auto" else self.language
        kargs = asr.transcribe_kargs
        had_vad = "vad_filter" in kargs
        previous_vad = kargs.get("vad_filter")
        kargs["vad_filter"] = self.vad
        self._online.asr = asr
        try:
            self._online.insert_audio_chunk(audio)
            output.append(self._online.process_iter()[2])
        finally:
            self._online.asr = self._unbound
            asr.original_language = previous_language
            if had_vad:
                kargs["vad_filter"] = previous_vad
            else:
                kargs.pop("vad_filter", None)
        return "".join(output)

    def finish(self):
        text = self._online.finish()[2]
        self._online.init()
        return text
