import shutil
import unittest
import uuid
from pathlib import Path

from src.skills import MAX_FRONTMATTER_SIZE, MAX_SKILL_SIZE, SkillError, Skills


class SkillsTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(__file__).resolve().parent / (".skill-test-" + uuid.uuid4().hex)
        self.workspace.mkdir()
        self.addCleanup(shutil.rmtree, self.workspace)
        self.skills = Skills(self.workspace)

    def write_skill(self, directory: str, content: str) -> Path:
        skill_directory = self.workspace / "skills" / directory
        skill_directory.mkdir(parents=True, exist_ok=True)
        path = skill_directory / "SKILL.md"
        path.write_bytes(content.encode("utf-8"))
        return path

    def test_definitions_metadata_and_on_demand_load(self):
        self.write_skill("example", '---\nname: example\ndescription: "A useful skill"\n---\n# Instructions\n\nDo this.\n')
        (self.workspace / "skills" / "example" / "helper.py").write_text(
            "raise RuntimeError('must never be run')", encoding="utf-8",
        )
        self.write_skill("other", "---\nname: other\ndescription: Another skill\n---\nOther body.\n")

        self.assertEqual(self.skills.definitions(), [
            {"name": "example", "description": "A useful skill"},
            {"name": "other", "description": "Another skill"},
        ])
        self.assertEqual(self.skills.metadata("example"), {
            "name": "example", "description": "A useful skill",
        })
        self.assertEqual(self.skills.load("example"), "# Instructions\n\nDo this.\n")
        self.assertEqual(self.skills.load_skill("other"), "Other body.\n")
        self.assertNotIn("helper.py", str(self.skills.definitions()))
        self.assertNotIn("Other body", self.skills.load("example"))

    def test_missing_skills_directory_is_empty(self):
        self.assertEqual(self.skills.definitions(), [])
        with self.assertRaisesRegex(SkillError, "Unknown skill"):
            self.skills.load("missing")

    def test_execute_validates_tool_and_arguments(self):
        self.write_skill("example", "---\nname: example\ndescription: A skill\n---\nBody\n")
        self.assertEqual(self.skills.execute("load_skill", {"name": "example"}), "Body\n")
        for arguments in (None, "example", {}, {"name": "example", "extra": 1},
                          {"name": 3}, {"name": "../example"}, {"name": "missing"}):
            with self.subTest(arguments=arguments), self.assertRaises(SkillError):
                self.skills.execute("load_skill", arguments)
        with self.assertRaisesRegex(SkillError, "Unknown skill tool"):
            self.skills.execute("other", {"name": "example"})

    def test_only_direct_skill_md_files_are_discovered(self):
        self.write_skill("example", "---\nname: example\ndescription: A skill\n---\nBody\n")
        nested = self.workspace / "skills" / "example" / "references"
        nested.mkdir()
        (nested / "SKILL.md").write_text(
            "---\nname: hidden\ndescription: Hidden\n---\nHidden body\n", encoding="utf-8",
        )
        (self.workspace / "skills" / "unrelated.txt").write_text("not a skill", encoding="utf-8")
        self.assertEqual([item["name"] for item in self.skills.definitions()], ["example"])

    def test_rejects_bad_names_and_missing_skills(self):
        self.write_skill("example", "---\nname: example\ndescription: A skill\n---\nBody\n")
        for name in ("../example", "Example", "", 4):
            with self.subTest(name=name), self.assertRaisesRegex(SkillError, "Skill name"):
                self.skills.load(name)
        with self.assertRaisesRegex(SkillError, "Unknown skill"):
            self.skills.metadata("unknown")

    def test_requires_frontmatter_fields_and_valid_strings(self):
        invalid_documents = (
            "# no frontmatter\n",
            "---\nname: example\n---\nBody\n",
            "---\nname: example\ndescription: true\n---\nBody\n",
            "---\nname: example\ndescription: First\ndescription: Second\n---\nBody\n",
            "---\nname: example\nextra: unsupported\n description: indented\n---\nBody\n",
        )
        for document in invalid_documents:
            with self.subTest(document=document):
                self.write_skill("example", document)
                with self.assertRaises(SkillError):
                    self.skills.definitions()

    def test_supports_literal_and_folded_yaml_descriptions(self):
        self.write_skill("example", (
            "---\nname: example\ndescription: >-\n  First line\n  second line\n\n  New paragraph\n---\nBody\n"
        ))
        self.assertEqual(
            self.skills.metadata("example")["description"],
            "First line second line\n\nNew paragraph",
        )
        self.write_skill("example", (
            "---\nname: example\ndescription: |-\n  First line\n  second line\n---\nBody\n"
        ))
        self.assertEqual(self.skills.metadata("example")["description"], "First line\nsecond line")

    def test_rejects_duplicate_or_mismatched_names(self):
        self.write_skill("first", "---\nname: first\ndescription: First\n---\n")
        self.write_skill("second", "---\nname: first\ndescription: Duplicate\n---\n")
        with self.assertRaisesRegex(SkillError, "Duplicate skill name"):
            self.skills.definitions()

        (self.workspace / "skills" / "second" / "SKILL.md").unlink()
        self.write_skill("second", "---\nname: other\ndescription: Mismatch\n---\n")
        with self.assertRaisesRegex(SkillError, "must match directory name"):
            self.skills.definitions()

    def test_rejects_oversized_files_and_frontmatter(self):
        oversized = self.write_skill("example", "---\nname: example\ndescription: A skill\n---\n")
        oversized.write_bytes(b"x" * (MAX_SKILL_SIZE + 1))
        with self.assertRaisesRegex(SkillError, "maximum allowed"):
            self.skills.definitions()

        oversized.write_text(
            "---\nname: example\ndescription: " + ("x" * MAX_FRONTMATTER_SIZE) + "\n---\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SkillError, "frontmatter exceeds"):
            self.skills.definitions()

    def test_load_rejects_invalid_utf8_body(self):
        path = self.write_skill("example", "---\nname: example\ndescription: A skill\n---\nBody\n")
        path.write_bytes(path.read_bytes() + b"\xff")
        with self.assertRaisesRegex(SkillError, "valid UTF-8"):
            self.skills.load("example")


if __name__ == "__main__":
    unittest.main()
