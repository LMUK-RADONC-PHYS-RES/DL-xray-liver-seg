import os
import sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for sub in ("", "inference", "training", "analysis"):
    sys.path.insert(0, os.path.join(CODE, sub))
import config  # noqa: E402,F401  (adds auxiliary/ and models/)
