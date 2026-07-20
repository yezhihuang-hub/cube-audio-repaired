"""Verified local model provisioning helpers.

Network downloads belong to the repository-level reproducible provisioning
scripts, which record source URLs and SHA-256 values.  The runtime never fetches
or extracts an unverified archive during a user request.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import tarfile
from typing import Any, Iterable
import zipfile

logger = logging.getLogger(__name__)

DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE = (
    "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx"
)


class ModelProvisioningError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFile:
    relative_path: str
    sha256: str | None = None
    required: bool = True


BASE_MODEL_FILES = (
    ModelFile("sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt"),
    # Either float or int8 Paraformer is accepted; checked specially below.
    ModelFile("sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx"),
    ModelFile("sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
    ModelFile("silero_vad.onnx"),
)


def configured_speaker_embedding_model_file() -> str:
    speaker_file = os.environ.get(
        "SPEAKER_EMBEDDING_MODEL_FILE",
        DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
    ).strip()
    if (
        not speaker_file
        or Path(speaker_file).name != speaker_file
        or speaker_file in {".", ".."}
        or "/" in speaker_file
        or "\\" in speaker_file
    ):
        raise ModelProvisioningError(
            "SPEAKER_EMBEDDING_MODEL_FILE must be a filename, not a path"
        )
    return speaker_file


def configured_model_files() -> tuple[ModelFile, ...]:
    speaker_file = configured_speaker_embedding_model_file()
    return (*BASE_MODEL_FILES, ModelFile(speaker_file))


DEFAULT_MODEL_FILES = configured_model_files()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_destination(root: Path, member_name: str) -> Path:
    destination = (root / member_name).resolve()
    try:
        destination.relative_to(root.resolve())
    except ValueError as exc:
        raise ModelProvisioningError(
            f"archive member escapes destination: {member_name!r}"
        ) from exc
    return destination


def safe_extract_archive(archive: str | Path, destination: str | Path) -> None:
    """Extract ZIP/TAR only after validating every member destination."""

    source = Path(archive)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as bundle:
            for member in bundle.infolist():
                _safe_member_destination(target, member.filename)
                # Symlink entries can redirect later writes outside the root.
                mode = member.external_attr >> 16
                if mode & 0o170000 == 0o120000:
                    raise ModelProvisioningError(
                        f"archive symlink is not allowed: {member.filename!r}"
                    )
            bundle.extractall(target)
        return
    if tarfile.is_tarfile(source):
        with tarfile.open(source, mode="r:*") as bundle:
            members = bundle.getmembers()
            for member in members:
                _safe_member_destination(target, member.name)
                if member.issym() or member.islnk() or member.isdev():
                    raise ModelProvisioningError(
                        f"archive link/device is not allowed: {member.name!r}"
                    )
            bundle.extractall(target, members=members, filter="data")
        return
    raise ModelProvisioningError(f"unsupported model archive: {source}")


class ModelDownloader:
    """Compatibility name for a verifier-only runtime provisioner."""

    def __init__(
        self,
        model_dir: str | Path = "./models",
        *,
        manifest_path: str | Path | None = None,
        strict_hashes: bool | None = None,
    ):
        self.model_dir = str(model_dir)
        self._manifest_path = str(manifest_path) if manifest_path else None
        self._strict_hashes = strict_hashes
        self._last_error: str | None = None
        self._last_result: dict[str, Any] = {
            "verified": [],
            "missing": [],
            "corrupt": [],
            "verified_sha256": {},
        }

    @property
    def root(self) -> Path:
        return Path(self.model_dir).resolve()

    @property
    def manifest_path(self) -> Path:
        configured = self._manifest_path or os.environ.get("MODEL_MANIFEST_PATH")
        return Path(configured).resolve() if configured else self.root / "MODEL_MANIFEST.json"

    @property
    def strict_hashes(self) -> bool:
        if self._strict_hashes is not None:
            return bool(self._strict_hashes)
        return os.environ.get("MODEL_HASH_STRICT", "1") == "1"

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_result(self) -> dict[str, Any]:
        return {
            "verified": list(self._last_result["verified"]),
            "missing": list(self._last_result["missing"]),
            "corrupt": list(self._last_result["corrupt"]),
            "verified_sha256": dict(self._last_result["verified_sha256"]),
        }

    @property
    def verified_sha256(self) -> dict[str, str]:
        """Hashes recomputed successfully during the latest verification pass."""

        return dict(self._last_result["verified_sha256"])

    def _fail(self, message: str) -> bool:
        self._last_error = message
        logger.error(message)
        return False

    def load_manifest(self, path: str | Path) -> tuple[ModelFile, ...]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        files = data.get("files")
        if not isinstance(files, list):
            raise ModelProvisioningError("model manifest must contain a files list")
        parsed: list[ModelFile] = []
        seen: set[str] = set()
        for item in files:
            relative_path = str(item["path"]).replace("\\", "/")
            if not relative_path or relative_path in seen:
                raise ModelProvisioningError(
                    f"model manifest contains an empty/duplicate path: {relative_path!r}"
                )
            candidate = (self.root / relative_path).resolve()
            try:
                candidate.relative_to(self.root)
            except ValueError as exc:
                raise ModelProvisioningError(
                    f"model manifest path escapes model root: {relative_path!r}"
                ) from exc
            digest = str(item.get("sha256") or "").lower()
            if digest and (len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)):
                raise ModelProvisioningError(
                    f"invalid SHA-256 for {relative_path!r}: {digest!r}"
                )
            if self.strict_hashes and not digest:
                raise ModelProvisioningError(
                    f"strict model manifest entry lacks SHA-256: {relative_path!r}"
                )
            parsed.append(
                ModelFile(
                    relative_path=relative_path,
                    sha256=digest or None,
                    required=bool(item.get("required", True)),
                )
            )
            seen.add(relative_path)
        return tuple(parsed)

    def verify(self, files: Iterable[ModelFile] | None = None) -> dict[str, Any]:
        if files is None:
            files = configured_model_files()
        missing: list[str] = []
        corrupt: list[str] = []
        verified: list[str] = []
        verified_sha256: dict[str, str] = {}
        for item in files:
            path = self.root / item.relative_path
            if not path.is_file() or path.stat().st_size <= 0:
                if item.required:
                    missing.append(item.relative_path)
                continue
            if item.sha256:
                actual_sha256 = sha256_file(path).lower()
                if actual_sha256 != item.sha256.lower():
                    corrupt.append(item.relative_path)
                    continue
                verified_sha256[item.relative_path] = actual_sha256
            verified.append(item.relative_path)

        paraformer_candidates = [
            self.root / "sherpa-onnx-paraformer-zh-2024-03-09" / "model.int8.onnx",
            self.root / "sherpa-onnx-paraformer-zh-2024-03-09" / "model.onnx",
        ]
        if not any(path.is_file() and path.stat().st_size > 0 for path in paraformer_candidates):
            missing.append(
                "sherpa-onnx-paraformer-zh-2024-03-09/{model.int8.onnx|model.onnx}"
            )
        return {
            "verified": verified,
            "missing": missing,
            "corrupt": corrupt,
            "verified_sha256": verified_sha256,
        }

    def ensure_models_ready(self) -> bool:
        self._last_error = None
        self._last_result = {
            "verified": [],
            "missing": [],
            "corrupt": [],
            "verified_sha256": {},
        }
        manifest = self.manifest_path
        if manifest.is_file():
            try:
                files = self.load_manifest(manifest)
            except Exception as exc:
                return self._fail(f"Cannot load model manifest {manifest}: {exc}")
            try:
                selected_speaker_model = configured_speaker_embedding_model_file()
            except Exception as exc:
                return self._fail(f"Invalid selected speaker model: {exc}")
            selected_found = False
            selected_required: list[ModelFile] = []
            for item in files:
                if item.relative_path == selected_speaker_model:
                    selected_found = True
                    item = ModelFile(
                        relative_path=item.relative_path,
                        sha256=item.sha256,
                        required=True,
                    )
                selected_required.append(item)
            if not selected_found:
                return self._fail(
                    "Selected speaker model is absent from strict manifest: "
                    f"{selected_speaker_model}"
                )
            files = tuple(selected_required)
        elif self.strict_hashes:
            return self._fail(
                f"Strict model hashing is enabled but manifest is missing: {manifest}"
            )
        else:
            logger.warning(
                "MODEL_HASH_STRICT=0: falling back to existence-only model checks"
            )
            files = configured_model_files()

        try:
            result = self.verify(files)
        except Exception as exc:
            return self._fail(f"Model verification could not complete: {exc}")
        self._last_result = result
        if result["missing"] or result["corrupt"]:
            return self._fail(
                "Model verification failed; "
                f"missing={result['missing']}, corrupt={result['corrupt']}"
            )
        self._last_error = None
        logger.info(
            "Verified %s model files%s",
            len(result["verified"]),
            f" against {manifest}" if manifest.is_file() else "",
        )
        return True

    def download_model(self, *args, **kwargs) -> bool:
        raise ModelProvisioningError(
            "runtime downloads are disabled; use the repository provisioning scripts"
        )


model_downloader = ModelDownloader()


__all__ = [
    "DEFAULT_MODEL_FILES",
    "DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE",
    "ModelDownloader",
    "ModelFile",
    "ModelProvisioningError",
    "configured_model_files",
    "configured_speaker_embedding_model_file",
    "model_downloader",
    "safe_extract_archive",
    "sha256_file",
]
