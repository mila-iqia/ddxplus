import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import importlib.util

spec = importlib.util.spec_from_file_location("audit_splits", Path(__file__).resolve().parents[1] / "code" / "audit_splits.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
audit = module.audit


class SplitAuditTest(unittest.TestCase):
    def test_counts_distinct_rows_across_reordered_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, data in [('train', 'A,B\n1,2\n1,2\n'),
                                ('validate', 'B,A\n2,1\n'),
                                ('test', 'A,B\n1,3\n')]:
                with zipfile.ZipFile(root / f'release_{split}_patients.zip', 'w') as archive:
                    archive.writestr('patients', data)
            output = io.StringIO()
            with redirect_stdout(output):
                audit(root)
            self.assertIn('train: 2 rows, 1 distinct', output.getvalue())
            self.assertIn('train / validate: 1 distinct', output.getvalue())
            self.assertIn('train / test: 0 distinct', output.getvalue())
