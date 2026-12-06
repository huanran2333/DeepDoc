"""Bundled, read-only Deep Agents Skills and their public selection IDs."""

from pathlib import Path

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import DeleteResult, EditResult, FileUploadResponse, WriteResult


SKILL_IDS = frozenset({
    "information-extraction", "document-comparison", "comprehensive-analysis",
})
SKILL_SOURCE = "/skills/"
_SKILL_DIRECTORY = Path(__file__).resolve().parent / "builtin_skills"


def validate_skill_id(value: str | None) -> str | None:
    if value is not None and value not in SKILL_IDS:
        raise ValueError("Unknown Skill")
    return value


class ReadOnlySkillBackend(FilesystemBackend):
    """Expose only bundled Skill files through the CompositeBackend route."""

    def __init__(self) -> None:
        if any(not (_SKILL_DIRECTORY / skill_id / "SKILL.md").is_file() for skill_id in SKILL_IDS):
            raise RuntimeError("Bundled Skills are unavailable")
        super().__init__(root_dir=_SKILL_DIRECTORY, virtual_mode=True, max_file_size_mb=1)

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error="Skill files are read-only")

    def edit(self, file_path: str, old_string: str, new_string: str,
             replace_all: bool = False) -> EditResult:
        return EditResult(error="Skill files are read-only")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error="Skill files are read-only")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]
