"""Audio ingest / decode errors. These are per-file, never batch-fatal by themselves."""


class AudioDecodeError(Exception):
    """Raised when a source file cannot be decoded into a usable waveform."""

    def __init__(self, message: str, *, code: str = "decode_failed", original_filename: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.original_filename = original_filename
