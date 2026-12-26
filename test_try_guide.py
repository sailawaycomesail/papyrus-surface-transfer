# SPDX-License-Identifier: MIT
"""Regression checks for the two paths into the VC3D examples."""

from hashlib import sha256
from pathlib import Path
import re
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/sailawaycomesail/papyrus-surface-transfer"
GUIDE = (ROOT / "TRY.md").read_text(encoding="utf-8")
INSTALL = (
    (ROOT / "USAGE.md")
    .read_text(encoding="utf-8")
    .split("## Install\n", 1)[1]
    .split("\n## ", 1)[0]
)


class FirstVisit(unittest.TestCase):
    def test_full_install_points_at_release_with_advertised_scripts(self):
        citation = (ROOT / "CITATION.cff").read_text()
        tag = "v" + re.search(r'^version: "([^"]+)"$', citation, re.MULTILINE)[1]
        self.assertIn(f"{REPO}/tree/{tag})", INSTALL)
        self.assertIn(f"git clone --depth 1 --branch {tag} {REPO}.git", INSTALL)
        self.assertEqual(set(re.findall(r"\bv\d+\.\d+\.\d+\b", INSTALL)), {tag})
        for script in (
            "support_kit.py",
            "support_render.py",
            "support_study.py",
            "support_view.py",
            "transfer.py",
        ):
            self.assertTrue((ROOT / script).is_file(), script)
        self.assertIn("python support_kit.py --verify", INSTALL)

    def test_standalone_kit_and_checksum(self):
        name = "PHerc0343P-rescue.zip"
        z = ROOT / "results/support" / name
        self.assertIn(sha256(z.read_bytes()).hexdigest(), GUIDE)
        self.assertIn(
            "uv run --python 3.14 --with-requirements requirements.txt support_demo.py --output directed-result",
            GUIDE,
        )
        with ZipFile(z) as archive:
            self.assertTrue(
                {
                    "requirements.txt",
                    "support_demo.py",
                    "SHA256SUMS",
                    "project/field.json",
                }.issubset(archive.namelist())
            )
        self.assertIn("(5, 312, 312) 535 84 134", GUIDE)

    def test_feedback_is_optional_and_public(self):
        template = "field-report.md"
        form = (ROOT / ".github" / "ISSUE_TEMPLATE" / template).read_text()
        self.assertTrue(form.startswith("---\nname:"))
        self.assertIn("This report is public", form)
        for page in (GUIDE, (ROOT / "README.md").read_text()):
            self.assertIn(f"{REPO}/issues/new?template={template}", page)
        self.assertIn("raw logs private", GUIDE)


if __name__ == "__main__":
    unittest.main()
