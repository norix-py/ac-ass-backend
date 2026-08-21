from pydantic import BaseModel, Field

from app.domain.internals import BatchFileRecord, FileIssue, ManifestRow


class BatchValidationResult(BaseModel):
    """Outcome of ZIP/folder/manifest validation. Inference is not run here."""

    can_proceed: bool
    fatal_code: str | None = None
    fatal_message: str | None = None
    manifest_name: str | None = None
    rows: list[ManifestRow] = Field(default_factory=list)
    files: list[BatchFileRecord] = Field(default_factory=list)
    issues: list[FileIssue] = Field(default_factory=list)

    @property
    def processable_files(self) -> list[BatchFileRecord]:
        return [record for record in self.files if record.processable]

    @property
    def original_filenames(self) -> list[str]:
        return [record.original_filename for record in self.files]
