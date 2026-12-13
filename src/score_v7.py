"""Apply frozen Cycling calibration to a v2 raw score and UTF-8 essay."""

import argparse
import json
from pathlib import Path
from calibration_core import ROOT, features, predict
from evaluate import parse_score

MODEL = json.loads((ROOT / "configs/calibration.json").read_text())


def calibrate_score(essay, raw):
    score = parse_score(str(raw))
    return predict(features({"essay": essay}, score), MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_score")
    parser.add_argument("essay", type=Path)
    args = parser.parse_args()
    print(calibrate_score(args.essay.read_text(encoding="utf-8"), args.raw_score))
