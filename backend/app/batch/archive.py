from __future__ import annotations

import zipfile
from pathlib import Path

from app.batch.errors import BatchErrorCode, BatchValidationError

IGNORED_BASENAMES = {".ds_store", "thumbs.db", "desktop.ini"}
ZIP_LOCAL_FILE_MAGIC = b"PK\x03\x04"
ZIP_EMPTY_MAGIC = b"PK\x05\x06"
ZIP_SPANNED_MAGIC = b"PK\x07\x08"
_READ_CHUNK = 1024 * 1024


def looks_like_zip(data: bytes) -> bool:
    """Reject uploads that are clearly not ZIP archives (content-type is untrusted)."""
    if len(data) < 4:
        return False
    prefix = data[:4]
    return prefix in {ZIP_LOCAL_FILE_MAGIC, ZIP_EMPTY_MAGIC, ZIP_SPANNED_MAGIC}


def sanitize_upload_filename(filename: str) -> str:
    """Keep only the basename and strip path separators / control characters."""
    name = Path(filename.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."}:
        raise BatchValidationError(
            BatchErrorCode.UNSAFE_ARCHIVE,
            "Upload filename is missing or unsafe.",
        )
    if any(ord(ch) < 32 for ch in name) or "\x00" in name:
        raise BatchValidationError(
            BatchErrorCode.UNSAFE_ARCHIVE,
            "Upload filename contains illegal characters.",
        )
    return name


def is_ignored_member(name: str) -> bool:
    normalized = name.replace("\\", "/").strip()
    if normalized.endswith("/"):
        return True
    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts:
        return True
    if parts[0] == "__MACOSX":
        return True
    basename = parts[-1]
    if basename.startswith("._"):
        return True
    return basename.lower() in IGNORED_BASENAMES


def normalize_archive_path(name: str) -> str:
    return name.replace("\\", "/").strip()


def is_path_traversal(name: str) -> bool:
    normalized = normalize_archive_path(name)
    if normalized.startswith("/") or normalized.startswith("\\"):
        return True
    if ":" in normalized.split("/")[0] and len(normalized.split("/")[0]) <= 3:
        # Windows drive prefix such as C:/...
        return True
    parts = [part for part in normalized.split("/") if part]
    return any(part == ".." for part in parts)


def is_root_level_file(name: str) -> bool:
    if is_ignored_member(name):
        return False
    normalized = normalize_archive_path(name)
    parts = [part for part in normalized.split("/") if part and part != "."]
    return len(parts) == 1


def root_basename(name: str) -> str:
    parts = [part for part in normalize_archive_path(name).split("/") if part and part != "."]
    return parts[-1] if parts else ""


def inspect_zip_members(archive: zipfile.ZipFile) -> tuple[list[str], list[str], list[str]]:
    """Return (root_files, nested_files, traversal_members)."""
    root_files: list[str] = []
    nested_files: list[str] = []
    traversal: list[str] = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if is_path_traversal(name):
            traversal.append(name)
            continue
        if is_ignored_member(name):
            continue
        if bool(info.flag_bits & 0x1):
            raise BatchValidationError(
                BatchErrorCode.ENCRYPTED_ARCHIVE,
                f"Encrypted ZIP member is not allowed: {name}",
            )
        if is_root_level_file(name):
            root_files.append(root_basename(name))
        else:
            nested_files.append(name)
    return root_files, nested_files, traversal


def extract_zip_safely(
    zip_path: Path,
    destination: Path,
    *,
    max_uncompressed_bytes: int,
) -> list[str]:
    """Extract root-level files only. Never writes outside destination."""
    destination.mkdir(parents=True, exist_ok=True)
    dest_root = destination.resolve()

    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise BatchValidationError(
            BatchErrorCode.NOT_A_ZIP,
            "Uploaded file is not a valid ZIP archive.",
        ) from exc

    with archive:
        uncompressed = sum(info.file_size for info in archive.infolist() if not info.is_dir())
        if uncompressed > max_uncompressed_bytes:
            raise BatchValidationError(
                BatchErrorCode.ARCHIVE_TOO_LARGE,
                "Archive uncompressed size exceeds the configured limit.",
            )

        root_files, _nested, traversal = inspect_zip_members(archive)
        if traversal:
            raise BatchValidationError(
                BatchErrorCode.PATH_TRAVERSAL,
                "Archive contains path-traversal entries and was rejected.",
            )

        extracted: list[str] = []
        seen: set[str] = set()
        total_written = 0
        for info in archive.infolist():
            if info.is_dir() or is_ignored_member(info.filename) or not is_root_level_file(info.filename):
                continue
            basename = root_basename(info.filename)
            if basename in seen:
                continue
            if any(ord(ch) < 32 for ch in basename) or "\x00" in basename:
                raise BatchValidationError(
                    BatchErrorCode.UNSAFE_ARCHIVE,
                    "Archive member name contains illegal characters.",
                )
            seen.add(basename)
            target = (dest_root / basename).resolve()
            if target == dest_root or not target.is_relative_to(dest_root):
                raise BatchValidationError(
                    BatchErrorCode.UNSAFE_ARCHIVE,
                    "Refusing to extract a member outside the destination directory.",
                )
            if target.exists() and target.is_symlink():
                raise BatchValidationError(
                    BatchErrorCode.UNSAFE_ARCHIVE,
                    "Refusing to overwrite a symlink inside the destination directory.",
                )
            written = 0
            with archive.open(info) as source, target.open("wb") as handle:
                while True:
                    chunk = source.read(_READ_CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    total_written += len(chunk)
                    if (
                        written > max_uncompressed_bytes
                        or total_written > max_uncompressed_bytes
                        or (info.file_size and written > info.file_size + _READ_CHUNK)
                    ):
                        handle.close()
                        target.unlink(missing_ok=True)
                        raise BatchValidationError(
                            BatchErrorCode.ARCHIVE_TOO_LARGE,
                            "Archive member exceeded the configured size limit during extraction.",
                        )
                    handle.write(chunk)
            if target.is_symlink():
                target.unlink()
                raise BatchValidationError(
                    BatchErrorCode.UNSAFE_ARCHIVE,
                    "Archive member extracted as a symlink.",
                )
            extracted.append(basename)
        return extracted
