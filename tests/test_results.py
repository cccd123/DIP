import csv
from pathlib import Path
import runpy
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EXPECTED_COUNTS = {1: 6, 2: 8, 3: 10, 4: 9, 5: 5, 6: 8, 7: 5}


class ResultTests(unittest.TestCase):
    def test_outputs_complete_and_readable(self):
        for number, count in EXPECTED_COUNTS.items():
            folder = ROOT / "output" / f"exp{number}"
            with self.subTest(experiment=number):
                files = list(folder.glob("*"))
                self.assertEqual(len(files), count, "请先运行 python run_all.py")
                for path in files:
                    self.assertGreater(path.stat().st_size, 0, path.name)
                    if path.suffix == ".png":
                        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
                        self.assertIsNotNone(image, path.name)
                    elif path.suffix == ".csv":
                        with path.open(encoding="utf-8-sig", newline="") as stream:
                            rows = list(csv.reader(stream))
                        self.assertGreater(len(rows), 1, path.name)
                        self.assertTrue(all(len(row) == len(rows[0]) for row in rows), path.name)
                    else:
                        self.fail(f"意外结果文件：{path}")

    def test_equalization_matches_opencv(self):
        experiment = runpy.run_path(str(ROOT / "code" / "exp1_histogram.py"))
        np.testing.assert_array_equal(experiment["y_eq"], cv2.equalizeHist(experiment["y_src"]))

    def test_gamma_identity_and_monotonicity(self):
        experiment = runpy.run_path(str(ROOT / "code" / "exp2_gamma.py"))
        np.testing.assert_array_equal(experiment["results"][1.0], experiment["src"])
        for gamma in experiment["GAMMAS"]:
            lut = experiment["gamma_lut"](gamma)
            self.assertEqual((int(lut[0]), int(lut[-1])), (0, 255))
            self.assertTrue(np.all(np.diff(lut.astype(int)) >= 0))

    def test_frequency_reconstruction(self):
        experiment = runpy.run_path(str(ROOT / "code" / "exp5_frequency.py"))
        np.testing.assert_allclose(experiment["inverse"](experiment["F"]), experiment["src"], atol=1e-10)
        np.testing.assert_allclose(experiment["low"] + experiment["high"], experiment["src"], atol=1e-10)

    def test_wiener_improves_psnr(self):
        with (ROOT / "output" / "exp6" / "psnr.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(len(rows), 3)
        for row in rows[1:]:
            with self.subTest(degradation=row[0]):
                self.assertGreater(float(row[3]), float(row[1]))


if __name__ == "__main__":
    unittest.main()
