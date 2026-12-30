import os
import tempfile
import unittest
from pathlib import Path

from src.tools import Tools


class FourToolsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        self.tools = Tools(self.workspace)

    def test_write_read_and_edit_preserve_crlf(self):
        self.tools.execute("write", {"path": "nested/file.txt", "content": "one\r\ntwo\r\nthree\r\n"})
        self.assertEqual(self.tools.execute("read", {"path": "nested/file.txt", "offset": 2, "limit": 1}), "two\r\n")
        self.tools.execute("edit", {"path": "nested/file.txt", "edits": [
            {"oldText": "one", "newText": "ONE"}, {"oldText": "three", "newText": "THREE"},
        ]})
        self.assertEqual((self.workspace / "nested/file.txt").read_bytes(), b"ONE\r\ntwo\r\nTHREE\r\n")
        self.tools.execute("write", {"path": "nested/file.txt", "content": ""})
        self.assertEqual((self.workspace / "nested/file.txt").read_bytes(), b"")

    def test_edit_validates_all_edits_before_writing(self):
        path = self.workspace / "file"
        path.write_text("abc def abc", encoding="utf-8")
        for edits in (
            [{"oldText": "abc", "newText": "x"}],
            [{"oldText": "missing", "newText": "x"}],
            [{"oldText": "abc def", "newText": "x"}, {"oldText": "def abc", "newText": "y"}],
            [{"oldText": "", "newText": "x"}],
            [{"oldText": "def", "newText": 1}],
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.tools.execute("edit", {"path": "file", "edits": edits})
            self.assertEqual(path.read_text(encoding="utf-8"), "abc def abc")

    def test_bash_success_failure_timeout_and_truncation(self):
        self.assertIn("hello", self.tools.execute("bash", {"command": "echo hello"}))
        with self.assertRaisesRegex(ValueError, "exit code: 7"):
            self.tools.execute("bash", {"command": "exit 7"})
        command = "Start-Sleep -Seconds 2" if os.name == "nt" else "sleep 2"
        with self.assertRaisesRegex(ValueError, "timed out"):
            self.tools.execute("bash", {"command": command, "timeout": 0.1})
        command = "1..2100 | ForEach-Object { 'line' }" if os.name == "nt" else "yes line | head -n 2100"
        self.assertIn("Output truncated", self.tools.execute("bash", {"command": command}))
        with self.assertRaisesRegex(ValueError, "timeout"):
            self.tools.execute("bash", {"command": "echo hello", "timeout": True})

    def test_paths_and_read_arguments_are_validated(self):
        for name, args in (
            ("write", {"path": "../escape", "content": "x"}),
            ("edit", {"path": "../escape", "edits": []}),
            ("read", {"path": "../escape"}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "inside"):
                self.tools.execute(name, args)
        path = self.workspace / "file"
        path.write_bytes(b"a\nb\nc\n")
        self.assertEqual(self.tools.execute("read", {"path": "file", "offset": 2, "limit": 1}), "b\n")
        for offset in (0, -1, True, 1.5):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                self.tools.execute("read", {"path": "file", "offset": offset})

    def test_read_long_lines_offset_and_utf8_boundary(self):
        path = self.workspace / "file"
        path.write_bytes(b"a" * 100000 + b"\nsecond\n")
        self.assertEqual(self.tools.execute("read", {"path": "file", "offset": 2}), "second\n")
        path.write_bytes(b"a" * (50 * 1024 - 1) + "中".encode("utf-8") + b"\n")
        self.assertIn("Output truncated", self.tools.execute("read", {"path": "file"}))


if __name__ == "__main__":
    unittest.main()
