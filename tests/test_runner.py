import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import run_all


class RunnerTests(unittest.TestCase):
    def run_main(self, args, returncode=0):
        with patch.object(sys, "argv", ["run_all.py", *args]), \
                patch.object(run_all.subprocess, "run", return_value=subprocess.CompletedProcess([], returncode)) as run, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            status = run_all.main()
        return status, run

    def test_runs_all_in_order(self):
        status, run = self.run_main([])
        self.assertEqual(status, 0)
        self.assertEqual(run.call_count, 7)
        for call, name in zip(run.call_args_list, run_all.EXPERIMENTS):
            self.assertEqual(call.args[0], [sys.executable, "-u", str(run_all.ROOT / "code" / name)])
            self.assertEqual(call.kwargs["cwd"], run_all.ROOT)
            self.assertEqual(call.kwargs["env"]["PYTHONUTF8"], "1")

    def test_runs_selected_experiment(self):
        status, run = self.run_main(["--experiment", "2"])
        self.assertEqual(status, 0)
        run.assert_called_once()
        self.assertEqual(Path(run.call_args.args[0][-1]).name, "exp2_gamma.py")

    def test_stops_on_failure(self):
        status, run = self.run_main([], returncode=3)
        self.assertEqual(status, 3)
        run.assert_called_once()

    def test_rejects_invalid_experiment(self):
        for value in ("0", "8", "abc"):
            with self.subTest(value=value), self.assertRaises(SystemExit) as error:
                self.run_main(["--experiment", value])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
