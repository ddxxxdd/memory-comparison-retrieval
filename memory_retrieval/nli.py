"""Lightweight offline NLI contradiction scorer (auto GPU PyTorch or CPU ONNX FP32)."""

from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
from typing import Callable, Sequence
import warnings

import numpy as np

from .encoders import CPU_THREADS, resolve_device, validate_device_spec


DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_NLI_BACKEND = "auto"
DEFAULT_NLI_BATCH_SIZE = 8
DEFAULT_NLI_MAX_LENGTH = 512
ONNX_OPSET = 14
SUPPORTED_NLI_BACKENDS = (
    "auto",
    "pytorch_cuda_fp32",
    "pytorch_cuda_fp16",
    "onnx_fp32",
    "pytorch_fp32",
)
_PROB_TOL = 1e-6
_TRI_SIMPLEX_TOL = 1e-4

NLIScorer = Callable[[Sequence[tuple[str, str]]], Sequence[float]]


def default_onnx_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "memory_comparison_retrieval" / "nli_onnx"


def _resolve_label_index(id2label: dict, target_label: str) -> int:
    """Resolve a single class index dynamically from model config id2label."""
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError("NLI model config must define a nonempty id2label mapping")
    matches = []
    for raw_key, raw_label in id2label.items():
        if not isinstance(raw_label, str):
            raise ValueError(f"Invalid id2label entry for key {raw_key!r}: {raw_label!r}")
        if raw_label.strip().lower() == target_label:
            try:
                index = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-integer id2label key for {target_label}: {raw_key!r}") from exc
            if index < 0:
                raise ValueError(f"Negative id2label index for {target_label}: {index}")
            matches.append(index)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {target_label!r} label in id2label, got {id2label!r}")
    return matches[0]


def resolve_contradiction_index(id2label: dict) -> int:
    """Resolve the contradiction class index dynamically from model config id2label."""
    return _resolve_label_index(id2label, "contradiction")


def resolve_entailment_index(id2label: dict) -> int:
    """Resolve the entailment class index dynamically from model config id2label."""
    return _resolve_label_index(id2label, "entailment")


def resolve_tri_label_indices(id2label: dict) -> tuple[int, int, int]:
    """Resolve (entailment, neutral, contradiction) indices dynamically from id2label."""
    ent_idx = _resolve_label_index(id2label, "entailment")
    neu_idx = _resolve_label_index(id2label, "neutral")
    con_idx = _resolve_label_index(id2label, "contradiction")
    if len({ent_idx, neu_idx, con_idx}) != 3:
        raise ValueError(f"NLI tri-class label indices must be distinct, got {(ent_idx, neu_idx, con_idx)} from {id2label!r}")
    return ent_idx, neu_idx, con_idx


def validate_pairs(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    validated = []
    for item in pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("Each NLI input must be a (premise, hypothesis) pair")
        premise, hypothesis = item
        if not isinstance(premise, str) or not isinstance(hypothesis, str):
            raise ValueError("NLI premise and hypothesis must be strings")
        validated.append((premise, hypothesis))
    return validated


def validate_contradiction_probs(values: Sequence[float], expected_count: int) -> np.ndarray:
    """Convert scorer outputs to float64 and verify shape, finiteness, and [0, 1] bounds."""
    probs = np.asarray(values, dtype=np.float64)
    if probs.ndim != 1 or len(probs) != expected_count:
        raise ValueError(f"Expected {expected_count} NLI contradiction probabilities, got shape {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("NLI contradiction probabilities must be finite")
    if np.any(probs < -_PROB_TOL) or np.any(probs > 1.0 + _PROB_TOL):
        raise ValueError("NLI contradiction probabilities must lie in [0, 1]")
    return np.clip(probs, 0.0, 1.0)


def validate_tri_probs(
    values: Sequence[Sequence[float]], expected_count: int
) -> list[tuple[float, float, float]]:
    """Validate 3-class (entailment, neutral, contradiction) probability triples."""
    if expected_count == 0 and len(values) == 0:
        return []
    probs = np.asarray(values, dtype=np.float64)
    if probs.ndim != 2 or probs.shape != (expected_count, 3):
        raise ValueError(
            f"Expected {expected_count} NLI tri-class probability triples of shape ({expected_count}, 3), got {probs.shape}"
        )
    if not np.isfinite(probs).all():
        raise ValueError("NLI tri-class probabilities must be finite")
    if np.any(probs < -_PROB_TOL) or np.any(probs > 1.0 + _PROB_TOL):
        raise ValueError("NLI tri-class probabilities must lie in [0, 1]")
    clipped = np.clip(probs, 0.0, 1.0)
    if expected_count > 0:
        row_sums = clipped.sum(axis=1)
        if np.any(np.abs(row_sums - 1.0) > _TRI_SIMPLEX_TOL):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"NLI tri-class probabilities must sum to 1 within {_TRI_SIMPLEX_TOL}, max error={max_err:.3e}"
            )
    return [(float(row[0]), float(row[1]), float(row[2])) for row in clipped]


def iter_length_sorted_batches(pairs: Sequence[tuple[str, str]], batch_size: int):
    """Yield (original_indices, batch_pairs) sorted by combined text length for dynamic padding."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        yield indices, [pairs[i] for i in indices]


def _softmax(logits: np.ndarray) -> np.ndarray:
    array = np.asarray(logits, dtype=np.float64)
    shifted = array - np.max(array, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _onnx_cache_path(model_name_or_path: str, cache_dir: Path, opset: int, transformers_version: str) -> Path:
    resolved = str(Path(model_name_or_path).resolve()) if Path(model_name_or_path).exists() else model_name_or_path
    digest = hashlib.sha256(
        f"{resolved}|opset={opset}|transformers={transformers_version}|fp32".encode("utf-8")
    ).hexdigest()[:16]
    safe_name = Path(model_name_or_path).name.replace("/", "_") or "nli_model"
    return cache_dir / f"{safe_name}-{digest}-opset{opset}-fp32.onnx"


def _make_ort_session(onnx_path: Path, cpu_threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = cpu_threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])


def _export_onnx_fp32(model, tokenizer, onnx_path: Path, max_length: int, opset: int):
    import onnx
    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sample = tokenizer(["short", "dummy premise with clearly more tokens to trigger right padding"],
                       ["ok", "dummy hypothesis text adding extra length for the second pair"],
                       padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    mask = sample["attention_mask"]
    if not (bool((mask == 0).any()) and bool((mask == 1).any())):
        raise ValueError("ONNX export dummy batch must contain both 0 and 1 in attention_mask")
    input_names = [key for key in ("input_ids", "attention_mask", "token_type_ids") if key in sample]
    dummy_args = tuple(sample[key] for key in input_names)
    dynamic_axes = {key: {0: "batch", 1: "seq"} for key in input_names}
    dynamic_axes["logits"] = {0: "batch"}

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, base, names):
            super().__init__()
            self.base = base
            self.names = names

        def forward(self, *args):
            return self.base(**dict(zip(self.names, args))).logits

    tmp_path = onnx_path.with_name(f".{onnx_path.name}.{os.getpid()}.tmp")
    try:
        wrapper = _LogitsWrapper(model, input_names).eval()
        export_kwargs = {
            "input_names": input_names,
            "output_names": ["logits"],
            "dynamic_axes": dynamic_axes,
            "opset_version": opset,
            "do_constant_folding": True,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(wrapper, dummy_args, str(tmp_path), **export_kwargs)
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, onnx_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class LocalNLIScorer:
    """Offline-first NLI contradiction scorer (no INT8 quantization).

    With `backend="auto"` (default), uses `pytorch_cuda_fp32` when CUDA is available
    (unless `device="cpu"` is requested), otherwise uses ONNX Runtime FP32 (cached
    static `.onnx` export, opset >= 14, length sorting, dynamic padding) with fallback
    to `pytorch_fp32`. Explicit INT8 backends are rejected.
    """

    def __init__(
        self,
        model: str | Path = DEFAULT_NLI_MODEL,
        *,
        backend: str = DEFAULT_NLI_BACKEND,
        device: str = "auto",
        batch_size: int = DEFAULT_NLI_BATCH_SIZE,
        max_length: int = DEFAULT_NLI_MAX_LENGTH,
        cpu_threads: int = CPU_THREADS,
        opset: int = ONNX_OPSET,
        onnx_cache_dir: str | Path | None = None,
        fallback_to_pytorch: bool = True,
    ):
        if backend not in SUPPORTED_NLI_BACKENDS:
            raise ValueError(f"Unsupported NLI backend {backend!r}; expected one of {SUPPORTED_NLI_BACKENDS}")
        validated_device = validate_device_spec(device)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        if type(opset) is not int or opset < 14:
            raise ValueError("ONNX opset must be an integer >= 14")
        if backend in ("pytorch_cuda_fp32", "pytorch_cuda_fp16") and validated_device == "cpu":
            raise ValueError(f"Backend {backend!r} requires CUDA and cannot use device='cpu'")
        self.model_name = str(model)
        self.backend = backend
        self.requested_device = validated_device
        self.batch_size = batch_size
        self.max_length = max_length
        self.cpu_threads = cpu_threads
        self.opset = opset
        self.onnx_cache_dir = Path(onnx_cache_dir) if onnx_cache_dir is not None else default_onnx_cache_dir()
        self.fallback_to_pytorch = bool(fallback_to_pytorch)

        self._tokenizer = None
        self._torch_model = None
        self._ort_session = None
        self._ort_input_names: list[str] = []
        self._id2label: dict[int, str] | None = None
        self._entailment_index: int | None = None
        self._neutral_index: int | None = None
        self._contradiction_index: int | None = None
        self._actual_backend: str | None = None
        self._device: str | None = None
        self._gpu_name: str | None = None
        self._precision: str | None = None
        self._onnx_path: Path | None = None
        self._fallback_reason: str | None = None

    def _select_backend_and_device(self) -> tuple[str, str, str | None]:
        if self.backend == "auto":
            resolved_dev, gpu_name = resolve_device(self.requested_device)
            if resolved_dev.startswith("cuda:"):
                return "pytorch_cuda_fp32", resolved_dev, gpu_name
            return "onnx_fp32", "cpu", None
        if self.backend in ("pytorch_cuda_fp32", "pytorch_cuda_fp16"):
            cuda_request = "cuda" if self.requested_device == "auto" else self.requested_device
            resolved_dev, gpu_name = resolve_device(cuda_request)
            return self.backend, resolved_dev, gpu_name
        return self.backend, "cpu", None

    def load(self):
        if self._actual_backend is not None:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        chosen_backend, target_device, gpu_name = self._select_backend_and_device()
        torch.set_num_threads(self.cpu_threads)
        config = AutoConfig.from_pretrained(self.model_name, local_files_only=True)
        id2label_raw = getattr(config, "id2label", None)
        self._entailment_index, self._neutral_index, self._contradiction_index = resolve_tri_label_indices(id2label_raw)
        self._id2label = {int(k): str(v) for k, v in id2label_raw.items()}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        self._device = target_device
        self._gpu_name = gpu_name

        if chosen_backend in ("pytorch_cuda_fp32", "pytorch_cuda_fp16"):
            dtype = torch.float16 if chosen_backend == "pytorch_cuda_fp16" else torch.float32
            self._torch_model = (
                AutoModelForSequenceClassification.from_pretrained(self.model_name, local_files_only=True)
                .to(device=target_device, dtype=dtype)
                .eval()
            )
            self._precision = "float16" if chosen_backend == "pytorch_cuda_fp16" else "float32"
            self._actual_backend = chosen_backend
            return

        if chosen_backend == "pytorch_fp32":
            self._torch_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            ).eval()
            self._precision = "float32"
            self._actual_backend = "pytorch_fp32"
            return

        onnx_path = _onnx_cache_path(self.model_name, self.onnx_cache_dir, self.opset, transformers.__version__)
        try:
            import onnxruntime  # noqa: F401
            if not onnx_path.is_file():
                torch_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, local_files_only=True
                ).eval()
                _export_onnx_fp32(torch_model, self._tokenizer, onnx_path, self.max_length, self.opset)
                del torch_model
            session = _make_ort_session(onnx_path, self.cpu_threads)
            self._ort_session = session
            # Read graph inputs dynamically because unused inputs (e.g. token_type_ids when
            # type_vocab_size=0 in DeBERTa-v3) are pruned during ONNX export.
            self._ort_input_names = [inp.name for inp in session.get_inputs()]
            self._onnx_path = onnx_path
            self._precision = "float32"
            self._actual_backend = "onnx_fp32"
        except Exception as exc:
            if not self.fallback_to_pytorch:
                raise
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"Falling back from onnx_fp32 to pytorch_fp32 ({self._fallback_reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            self._torch_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            ).eval()
            self._precision = "float32"
            self._actual_backend = "pytorch_fp32"

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return self.score(pairs)

    def _score_tri_array(self, clean_pairs: list[tuple[str, str]]) -> np.ndarray:
        self.load()
        tri = np.empty((len(clean_pairs), 3), dtype=np.float64)
        label_order = (self._entailment_index, self._neutral_index, self._contradiction_index)
        if self._actual_backend == "onnx_fp32":
            for indices, batch in iter_length_sorted_batches(clean_pairs, self.batch_size):
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                encoded = self._tokenizer(
                    premises, hypotheses, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="np",
                )
                feeds = {name: encoded[name].astype(np.int64, copy=False) for name in self._ort_input_names}
                logits = self._ort_session.run(["logits"], feeds)[0]
                batch_probs = _softmax(logits)
                for pos, orig_idx in enumerate(indices):
                    tri[orig_idx, 0] = float(batch_probs[pos, label_order[0]])
                    tri[orig_idx, 1] = float(batch_probs[pos, label_order[1]])
                    tri[orig_idx, 2] = float(batch_probs[pos, label_order[2]])
        else:
            import torch
            is_cuda = self._device is not None and self._device.startswith("cuda:")
            with torch.no_grad():
                for indices, batch in iter_length_sorted_batches(clean_pairs, self.batch_size):
                    premises = [p for p, _ in batch]
                    hypotheses = [h for _, h in batch]
                    encoded = self._tokenizer(
                        premises, hypotheses, padding=True, truncation=True,
                        max_length=self.max_length, return_tensors="pt",
                    )
                    if is_cuda:
                        encoded = {name: tensor.to(self._device) for name, tensor in encoded.items()}
                    logits = self._torch_model(**encoded).logits
                    # Cast to float32 before softmax for numerical stability under FP16.
                    probs_in = logits.float() if self._precision == "float16" else logits
                    batch_probs = torch.softmax(probs_in, dim=-1).cpu().numpy()
                    for pos, orig_idx in enumerate(indices):
                        tri[orig_idx, 0] = float(batch_probs[pos, label_order[0]])
                        tri[orig_idx, 1] = float(batch_probs[pos, label_order[1]])
                        tri[orig_idx, 2] = float(batch_probs[pos, label_order[2]])
        return tri

    def score_tri_probs(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float, float]]:
        """Return (P_ent, P_neu, P_con) probability triples from one softmax forward pass."""
        clean_pairs = validate_pairs(pairs)
        if not clean_pairs:
            return []
        tri = self._score_tri_array(clean_pairs)
        return validate_tri_probs(tri, len(clean_pairs))

    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        clean_pairs = validate_pairs(pairs)
        if not clean_pairs:
            return np.zeros((0,), dtype=np.float64)
        tri = self._score_tri_array(clean_pairs)
        return validate_contradiction_probs(tri[:, 2], len(clean_pairs))

    def identity(self) -> dict:
        show_opset = self._actual_backend == "onnx_fp32" or (
            self._actual_backend is None and self.backend == "onnx_fp32"
        )
        return {
            "model": self.model_name,
            "requested_backend": self.backend,
            "actual_backend": self._actual_backend,
            "device": self._device,
            "gpu_name": self._gpu_name,
            "precision": self._precision,
            "quantization": None,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "cpu_threads": self.cpu_threads,
            "onnx_opset": self.opset if show_opset else None,
            "onnx_path": str(self._onnx_path) if self._onnx_path is not None else None,
            "id2label": self._id2label,
            "entailment_index": self._entailment_index,
            "neutral_index": self._neutral_index,
            "contradiction_index": self._contradiction_index,
            "fallback_reason": self._fallback_reason,
            "local_files_only": True,
        }
