"""run_all.py: make every figure of the paper (Figures 1 to 14 and Supplementary Figure S1) into Figures/.

Run:  python run_all.py              (all 15)
      python run_all.py 3 9 S1       (only those figures)
Each FigNN_*.py script can also be run on its own.
"""
import importlib
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCRIPTS = sorted(p.stem for p in ROOT.glob("Fig*_*.py")      # Fig01 ... Fig14, then FigS1
                 if p.stem.startswith("Fig"))                  # case-sensitive: not figlib.py


def main(only):
    want = {s.upper().lstrip("0") for s in only}
    for stem in SCRIPTS:
        num = stem.split("_")[0][3:]                         # "01", "14", "S1"
        if want and num.lstrip("0").upper() not in want:
            continue
        t = time.time()
        importlib.import_module(stem).main()
        print(f"{stem}: {time.time() - t:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
