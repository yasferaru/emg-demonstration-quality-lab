"""Every number quoted in README.md and docs/RESULTS.md must match its source table."""
import runpy
import unittest

from emgqlab.paths import REPO_ROOT


class TestClaims(unittest.TestCase):
    def test_readme_and_results_numbers_match_committed_tables(self) -> None:
        main = runpy.run_path(str(REPO_ROOT / "scripts" / "check_claims.py"))["main"]
        self.assertEqual(main(), 0, "scripts/check_claims.py found a mismatch (run it for details)")


if __name__ == "__main__":
    unittest.main()
