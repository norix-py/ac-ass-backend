class BatchErrorCode:
    NO_MANIFEST = "no_manifest"
    AMBIGUOUS_MANIFEST = "ambiguous_manifest"
    MISSING_NAME_COLUMN = "missing_name_column"
    INVALID_MANIFEST = "invalid_manifest"
    EMPTY_FILENAME = "empty_filename"
    DUPLICATE_MANIFEST_NAME = "duplicate_manifest_name"
    DUPLICATE_ARCHIVE_ENTRY = "duplicate_archive_entry"
    INVALID_LABELS = "invalid_labels"
    MISSING_AUDIO = "missing_audio"
    UNMATCHED_AUDIO = "unmatched_audio"
    UNSUPPORTED_EXTENSION = "unsupported_extension"
    NESTED_PATH = "nested_path"
    PATH_TRAVERSAL = "path_traversal"
    UNSAFE_ARCHIVE = "unsafe_archive"
    NOT_A_ZIP = "not_a_zip"
    ARCHIVE_TOO_LARGE = "archive_too_large"
    EMPTY_FILE = "empty_file"
    MALFORMED_AUDIO = "malformed_audio"
    ENCRYPTED_ARCHIVE = "encrypted_archive"


class BatchValidationError(Exception):
    """Fatal batch-level error. Per-file problems use FileIssue instead."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
