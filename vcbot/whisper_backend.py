"""Local WhisperStreaming inference and GPU memory accounting."""

import ctypes
import logging
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, files
from types import SimpleNamespace

import ctranslate2
from faster_whisper import WhisperModel, available_models as faster_whisper_models
from faster_whisper.vad import SpeechTimestampsMap, collect_chunks, get_speech_timestamps

from . import config
from .vendor.whisper_streaming.whisper_online import ASRBase, FasterWhisperASR, OnlineASRProcessor

log = logging.getLogger(__name__)

__all__ = [
    "StreamingTranscriber",
    "WhisperBackendError",
    "WhisperMemoryError",
    "available_models",
    "gpu_memory_budget",
    "gpu_status",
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
# Conservative estimates for the PyTorch models and their inference buffers.
ROCM_VRAM_GIB = {"tiny": 1, "base": 1, "small": 2, "medium": 5, "large": 10, "turbo": 6}
ROCM_DEVICE = "rocm:0"
TORCH_DEVICE = "cuda:0"  # PyTorch exposes AMD HIP devices through torch.cuda.


class WhisperBackendError(RuntimeError):
    pass


class WhisperMemoryError(WhisperBackendError):
    pass


def available_models(device=None):
    names = faster_whisper_models()
    if (device or config.settings.whisper_backend) in ("rocm", ROCM_DEVICE):
        # The ROCm path uses the official OpenAI checkpoints on Hugging Face.
        return [name for name in names if not name.startswith("distil-")]
    return names


def model_vram_bytes(name, device=None):
    sizes = ROCM_VRAM_GIB if device == ROCM_DEVICE else WHISPER_VRAM_GIB
    family = name.removeprefix("distil-").split(".", 1)[0].split("-", 1)[0]
    if name.endswith("turbo"):
        family = "turbo"
    return sizes.get(family, max(sizes.values())) * GIB


def _cuda_result(driver, result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise WhisperMemoryError(f"Could not query CUDA memory ({status.name}). Check the NVIDIA driver.")
    return values


class GpuMemoryBudget:
    def __init__(self, percent):
        self.percent = percent

    def allows(self, estimated_bytes):
        free, total, allocated, reserved = self.memory_info()
        other_usage = max(0, total - free - reserved)
        return (other_usage + max(allocated, estimated_bytes)) * 100 <= total * self.percent

    def error(self, name):
        return WhisperMemoryError(
            f"Whisper `{name}` does not fit within the {self.percent}% {self.backend} VRAM budget. "
            "Try a smaller model or free GPU memory."
        )


class CudaMemoryBudget(GpuMemoryBudget):
    backend = "CUDA"
    device = "cuda:0"  # CTranslate2's first visible GPU.

    def __init__(self, percent):
        super().__init__(percent)
        from cuda.bindings import driver

        self.driver = driver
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

    def memory_info(self):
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
        return free, total, allocated, reserved


class RocmMemoryBudget(GpuMemoryBudget):
    backend = "ROCm"
    device = ROCM_DEVICE

    def __init__(self, torch, percent):
        super().__init__(percent)
        self.cuda = torch.cuda
        self.name = self.cuda.get_device_name(TORCH_DEVICE)

    def memory_info(self):
        free, total = self.cuda.mem_get_info(TORCH_DEVICE)
        stats = self.cuda.memory_stats(TORCH_DEVICE)
        return free, total, stats.get("allocated_bytes.all.current", 0), stats.get("reserved_bytes.all.current", 0)


def cuda_memory_budget():
    try:
        count = ctranslate2.get_cuda_device_count()
    except RuntimeError as error:
        raise WhisperBackendError(f"CTranslate2 could not check for CUDA devices: {error}") from error
    if not count:
        return None
    _check_cuda_libraries()
    try:
        compute_types = ctranslate2.get_supported_compute_types("cuda", device_index=0)
        budget = CudaMemoryBudget(config.settings.whisper_vram_percent)
        budget.memory_info()
    except WhisperBackendError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        raise WhisperBackendError(
            f"CUDA initialization failed: {error}. Check the NVIDIA driver and install vcbot[cuda]."
        ) from error
    if "float16" not in compute_types:
        raise WhisperBackendError("CTranslate2's first CUDA GPU does not support float16.")
    return budget


def rocm_memory_budget():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise WhisperBackendError(f"Could not import PyTorch: {error}") from error
        raise WhisperBackendError(
            f"PyTorch is missing from `{sys.executable}`. Run the vcbot executable printed by the ROCm installer."
        ) from error
    except (ImportError, OSError, RuntimeError) as error:
        raise WhisperBackendError(f"Could not load PyTorch: {error}") from error
    if not torch.version.hip:
        raise WhisperBackendError("Installed PyTorch was built without ROCm (HIP).")
    try:
        from transformers import pipeline

        if not callable(pipeline):
            raise ImportError("ASR pipeline is missing")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise WhisperBackendError(f"Could not load Transformers ({error}). Install vcbot[rocm].") from error
    try:
        if not torch.cuda.is_available():
            return None
        _check_rocm_kernels()
        budget = RocmMemoryBudget(torch, config.settings.whisper_vram_percent)
        budget.memory_info()
    except WhisperBackendError:
        raise
    except (OSError, RuntimeError) as error:
        raise WhisperBackendError(f"PyTorch could not use the ROCm GPU: {error}") from error
    return budget


def _check_rocm_kernels():
    # Some incompatible ROCm builds enumerate the GPU but crash on the first kernel.
    # Test FP16 in a child so an incompatible build cannot take down the bot.
    code = f"""
import os
if os.name == "posix":
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import torch
sample = torch.ones((16, 16), device={TORCH_DEVICE!r}, dtype=torch.float16)
torch.mm(sample, sample)
torch.cuda.synchronize({TORCH_DEVICE!r})
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, errors="replace", timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise WhisperBackendError(f"Could not complete the ROCm FP16 test: {error}") from error
    if result.returncode:
        if result.returncode < 0:
            detail = f"process crashed (signal {-result.returncode})"
        else:
            lines = result.stderr.strip().splitlines()
            detail = lines[-1] if lines else f"exit code {result.returncode}"
        raise WhisperBackendError(
            f"ROCm FP16 test failed: {detail}. Use a PyTorch build compatible with your GPU and driver."
        )


def gpu_memory_budget():
    backend = config.settings.whisper_backend
    if backend == "cpu":
        return None
    cuda_error = None
    if backend in ("auto", "cuda"):
        try:
            budget = cuda_memory_budget()
            if budget is not None:
                return budget
        except WhisperBackendError as error:
            if backend == "cuda":
                raise
            cuda_error = error
        if backend == "cuda":
            raise WhisperBackendError("CTranslate2 sees no CUDA GPU. Check the driver and CUDA_VISIBLE_DEVICES.")
    try:
        budget = rocm_memory_budget()
        if budget is not None:
            return budget
    except WhisperBackendError:
        if backend == "rocm":
            raise
    if backend == "rocm":
        raise WhisperBackendError("PyTorch sees no ROCm GPU. Check the ROCm driver and visible devices.")
    if cuda_error is not None:
        raise cuda_error
    return None


def gpu_status():
    lines = ["**Whisper GPU support**", f"Configured backend: `{config.settings.whisper_backend}`"]
    for label, probe in (("CUDA (CTranslate2)", cuda_memory_budget), ("ROCm (PyTorch)", rocm_memory_budget)):
        try:
            budget = probe()
            if budget is None:
                status = "unavailable — no visible GPU"
            else:
                name = getattr(budget, "name", budget.device)
                status = f"available — {name}"
        except WhisperBackendError as error:
            status = f"unavailable — {' '.join(str(error).split())[:500]}"
        lines.append(f"**{label}:** {status}")
    return "\n".join(lines)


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


class RocmWhisperASR(ASRBase):
    sep = ""  # The Whisper tokenizer preserves spaces in each word.

    def load_model(self, modelsize=None, cache_dir=None, model_dir=None):
        from transformers import pipeline

        checkpoint = {"large-v1": "large", "large": "large-v3", "turbo": "large-v3-turbo"}.get(modelsize, modelsize)
        self.english_only = checkpoint.endswith(".en")
        return pipeline(
            "automatic-speech-recognition",
            model=model_dir or f"openai/whisper-{checkpoint}",
            device=TORCH_DEVICE,
            dtype="float16",
            model_kwargs={"cache_dir": cache_dir},
        )

    def transcribe(self, audio, init_prompt=""):
        timestamps = None
        if self.transcribe_kargs.get("vad_filter"):
            speech = get_speech_timestamps(audio)
            if not speech:
                return []
            sample_rate = OnlineASRProcessor.SAMPLING_RATE
            (audio,), _ = collect_chunks(audio, speech, sampling_rate=sample_rate)
            timestamps = SpeechTimestampsMap(speech, sample_rate)

        options = {"num_beams": 1, "do_sample": False}
        if not self.english_only:
            options["language"] = self.original_language
            options["task"] = "transcribe"
        if init_prompt:
            prompt_ids = self.model.tokenizer.get_prompt_ids(init_prompt, return_tensors="pt")
            options["prompt_ids"] = prompt_ids.to(TORCH_DEVICE)
        result = self.model(audio, return_timestamps="word", generate_kwargs=options)

        words = []
        for item in result["chunks"]:
            start, end = item["timestamp"]
            if start is None or end is None:
                continue
            if timestamps is not None:
                chunk = timestamps.get_chunk_index((start + end) / 2)
                start = timestamps.get_original_time(start, chunk)
                end = timestamps.get_original_time(end, chunk)
            words.append((start, end, item["text"]))
        return words

    def ts_words(self, words):
        return words

    def segments_end_ts(self, words):
        # The pipeline returns word boundaries; trim only at committed words.
        return [end for _, end, _ in words]


def whisper_load(name, device, language=None):
    log.info("Loading WhisperStreaming model %s", name)
    try:
        if device == ROCM_DEVICE:
            lang = config.settings.whisper_language if language is None else language
            return RocmWhisperASR(lang, modelsize=name)
        return LocalWhisperASR(name, device, language=language)
    except RuntimeError as error:
        if device != "cpu" and "out of memory" in str(error).lower():
            backend = "ROCm" if device == ROCM_DEVICE else "CUDA"
            raise WhisperMemoryError(
                f"{backend} ran out of memory loading Whisper `{name}`. Try a smaller model."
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
