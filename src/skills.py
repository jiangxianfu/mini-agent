import json
import re
from pathlib import Path


MAX_SKILL_SIZE = 100 * 1024
MAX_FRONTMATTER_SIZE = 16 * 1024
_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_FRONTMATTER_KEY = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):(?:[ \t]*(.*))?\Z")


class SkillError(ValueError):
    """Raised when a skill is missing or does not meet the on-disk contract."""


class Skills:
    """Read skill metadata and instruction bodies from a workspace's skills directory."""

    def __init__(self, workspace: Path | str = "."):
        self.workspace = Path(workspace).resolve()
        self.skills_dir = self.workspace / "skills"

    def definitions(self) -> list[dict[str, str]]:
        """Return the public name and description for each installed skill."""
        return [metadata for metadata, _ in self._catalog()]

    def metadata(self, name: str) -> dict[str, str]:
        """Return metadata for one skill without returning its instruction body."""
        self._validate_name(name)
        for metadata, _ in self._catalog():
            if metadata["name"] == name:
                return metadata
        raise SkillError(f"Unknown skill: {name}")

    def load(self, name: str) -> str:
        """Return one skill's Markdown body, without executing any of its content."""
        self._validate_name(name)
        for metadata, directory in self._catalog():
            if metadata["name"] != name:
                continue
            path = directory / "SKILL.md"
            self._validate_skill_file(path)
            try:
                content = path.read_bytes().decode("utf-8")
            except OSError as error:
                raise SkillError(f"Cannot read {path}: {error}") from error
            except UnicodeDecodeError as error:
                raise SkillError(f"{path}: SKILL.md must be valid UTF-8.") from error
            _, body = self._parse_frontmatter(content, path)
            return body
        raise SkillError(f"Unknown skill: {name}")

    def load_skill(self, name: str) -> str:
        """Explicitly named alias for load()."""
        return self.load(name)

    def execute(self, name: str, arguments: object) -> str:
        """Execute the load_skill tool with an object containing exactly one name."""
        if name != "load_skill":
            raise SkillError(f"Unknown skill tool: {name}")
        if not isinstance(arguments, dict) or set(arguments) != {"name"}:
            raise SkillError("load_skill requires an object containing only the name argument.")
        return self.load(arguments["name"])

    def _catalog(self) -> list[tuple[dict[str, str], Path]]:
        catalog: list[tuple[dict[str, str], Path]] = []
        seen: set[str] = set()
        for directory in self._skill_directories():
            metadata = self._read_metadata(directory)
            name = metadata["name"]
            if name in seen:
                raise SkillError(f"Duplicate skill name {name!r} in {self.skills_dir}.")
            seen.add(name)
            catalog.append((metadata, directory))
        for metadata, directory in catalog:
            if metadata["name"] != directory.name:
                raise SkillError(
                    f"{directory / 'SKILL.md'}: frontmatter name {metadata['name']!r} "
                    f"must match directory name {directory.name!r}."
                )
        return catalog

    @staticmethod
    def _validate_name(name: str) -> None:
        if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
            raise SkillError("Skill name must contain lowercase letters, digits, and single hyphens.")

    def _skill_directories(self) -> list[Path]:
        if not self.skills_dir.exists():
            return []
        if self.skills_dir.is_symlink() or not self.skills_dir.is_dir():
            raise SkillError(f"{self.skills_dir}: skills path must be a directory, not a symlink.")
        directories: list[Path] = []
        try:
            entries = sorted(self.skills_dir.iterdir(), key=lambda path: path.name)
        except OSError as error:
            raise SkillError(f"Cannot read skills directory {self.skills_dir}: {error}") from error
        for entry in entries:
            if entry.is_symlink():
                raise SkillError(f"{entry}: symbolic links are not allowed in the skills directory.")
            if entry.is_dir():
                if not _SKILL_NAME.fullmatch(entry.name):
                    raise SkillError(f"{entry}: skill directory name is invalid.")
                skill_file = entry / "SKILL.md"
                if not skill_file.exists():
                    raise SkillError(f"{skill_file}: required skill file is missing.")
                self._validate_skill_file(skill_file)
                directories.append(entry)
        return directories

    @staticmethod
    def _validate_skill_file(path: Path) -> None:
        if path.is_symlink() or not path.is_file():
            raise SkillError(f"{path}: expected a regular SKILL.md file, not a symlink.")
        try:
            size = path.stat().st_size
        except OSError as error:
            raise SkillError(f"Cannot inspect {path}: {error}") from error
        if size > MAX_SKILL_SIZE:
            raise SkillError(
                f"{path}: skill file is {size} bytes; maximum allowed is {MAX_SKILL_SIZE} bytes."
            )

    def _read_metadata(self, directory: Path) -> dict[str, str]:
        path = directory / "SKILL.md"
        self._validate_skill_file(path)
        try:
            with path.open("rb") as file:
                raw_content = file.read(MAX_FRONTMATTER_SIZE + 1)
        except OSError as error:
            raise SkillError(f"Cannot read {path}: {error}") from error
        frontmatter_lines = raw_content.splitlines(keepends=True)
        if not frontmatter_lines or frontmatter_lines[0].rstrip(b"\r\n") != b"---":
            raise SkillError(f"{path}: SKILL.md must start with YAML frontmatter delimited by '---'.")
        consumed = len(frontmatter_lines[0])
        for index, line in enumerate(frontmatter_lines[1:], start=1):
            consumed += len(line)
            if consumed > MAX_FRONTMATTER_SIZE:
                raise SkillError(
                    f"{path}: YAML frontmatter exceeds {MAX_FRONTMATTER_SIZE} bytes."
                )
            if line.rstrip(b"\r\n") == b"---":
                try:
                    frontmatter = b"".join(frontmatter_lines[:index + 1]).decode("utf-8")
                except UnicodeDecodeError as error:
                    raise SkillError(f"{path}: frontmatter must be valid UTF-8.") from error
                metadata, _ = self._parse_frontmatter(frontmatter, path)
                return metadata
        if len(raw_content) > MAX_FRONTMATTER_SIZE:
            raise SkillError(f"{path}: YAML frontmatter exceeds {MAX_FRONTMATTER_SIZE} bytes.")
        raise SkillError(f"{path}: YAML frontmatter closing '---' was not found.")

    @staticmethod
    def _parse_frontmatter(content: str, path: Path) -> tuple[dict[str, str], str]:
        lines = content.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != "---":
            raise SkillError(f"{path}: SKILL.md must start with YAML frontmatter delimited by '---'.")

        closing = None
        consumed = len(lines[0])
        for index, line in enumerate(lines[1:], start=1):
            consumed += len(line.encode("utf-8"))
            if consumed > MAX_FRONTMATTER_SIZE:
                raise SkillError(
                    f"{path}: YAML frontmatter exceeds {MAX_FRONTMATTER_SIZE} bytes."
                )
            if line.rstrip("\r\n") == "---":
                closing = index
                break
        if closing is None:
            raise SkillError(f"{path}: YAML frontmatter closing '---' was not found.")

        header_lines = [line.rstrip("\r\n") for line in lines[1:closing]]
        metadata = Skills._parse_yaml_metadata(header_lines, path)
        body = "".join(lines[closing + 1:])
        if body.startswith("\r\n"):
            body = body[2:]
        elif body.startswith("\n"):
            body = body[1:]
        return metadata, body

    @staticmethod
    def _parse_yaml_metadata(lines: list[str], path: Path) -> dict[str, str]:
        values: dict[str, str] = {}
        index = 0
        while index < len(lines):
            line = lines[index]
            index += 1
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = _FRONTMATTER_KEY.fullmatch(line)
            if not match:
                raise SkillError(f"{path}: invalid YAML frontmatter line {index + 1}: {line!r}.")
            key, raw_value = match.groups()
            if key not in {"name", "description"}:
                raise SkillError(f"{path}: unsupported frontmatter field {key!r}.")
            if key in values:
                raise SkillError(f"{path}: duplicate frontmatter key {key!r}.")
            raw_value = raw_value or ""
            if re.fullmatch(r"[|>](?:[+-]?[1-9]?|[1-9]?[+-]?)", raw_value):
                block: list[str] = []
                while index < len(lines) and (not lines[index].strip() or lines[index][0].isspace()):
                    block.append(lines[index].rstrip("\r\n"))
                    index += 1
                indents = [len(item) - len(item.lstrip()) for item in block if item.strip()]
                indent = min(indents, default=0)
                value_lines = [item[indent:] if item.strip() else "" for item in block]
                if raw_value[0] == ">":
                    folded: list[str] = []
                    for position, item in enumerate(value_lines):
                        folded.append(item)
                        if position < len(value_lines) - 1:
                            folded.append(" " if item and value_lines[position + 1] else "\n")
                    value = "".join(folded)
                else:
                    value = "\n".join(value_lines)
                if not raw_value.endswith("+"):
                    value = value.rstrip("\n")
                if not raw_value.endswith("-"):
                    value += "\n"
            else:
                value = Skills._parse_scalar(raw_value, path, key)
            if not value.strip():
                raise SkillError(f"{path}: frontmatter {key!r} must be a non-empty string.")
            values[key] = value

        missing = {"name", "description"} - values.keys()
        if missing:
            raise SkillError(f"{path}: missing required frontmatter field(s): {', '.join(sorted(missing))}.")
        if not _SKILL_NAME.fullmatch(values["name"]):
            raise SkillError(f"{path}: frontmatter name must be a lowercase skill slug.")
        return values

    @staticmethod
    def _parse_scalar(raw_value: str, path: Path, key: str) -> str:
        value = Skills._strip_yaml_comment(raw_value).strip()
        if value.startswith('"'):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as error:
                raise SkillError(f"{path}: invalid quoted YAML value for {key!r}.") from error
            if not isinstance(parsed, str):
                raise SkillError(f"{path}: frontmatter {key!r} must be a string.")
            return parsed
        if value.startswith("'"):
            if len(value) < 2 or not value.endswith("'"):
                raise SkillError(f"{path}: invalid quoted YAML value for {key!r}.")
            return value[1:-1].replace("''", "'")
        if (value in {"null", "Null", "NULL", "~", "true", "True", "TRUE",
                      "false", "False", "FALSE"}
                or re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value)
                or value.startswith(("[", "{", "!", "&", "*"))):
            raise SkillError(f"{path}: frontmatter {key!r} must be a string.")
        return value

    @staticmethod
    def _strip_yaml_comment(value: str) -> str:
        quote: str | None = None
        index = 0
        while index < len(value):
            char = value[index]
            if quote == "'":
                if char == "'" and index + 1 < len(value) and value[index + 1] == "'":
                    index += 2
                    continue
                if char == "'":
                    quote = None
            elif quote == '"':
                if char == "\\":
                    index += 2
                    continue
                if char == '"':
                    quote = None
            elif char in {"'", '"'}:
                quote = char
            elif char == "#" and (index == 0 or value[index - 1].isspace()):
                return value[:index].rstrip()
            index += 1
        return value
