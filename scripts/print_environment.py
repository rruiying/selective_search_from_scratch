from __future__ import annotations

import platform
import sys

import matplotlib
import numpy
import PIL
import scipy
import sklearn
import yaml


def main() -> None:
    print("=== System ===")
    print(f"Platform:        {platform.platform()}")
    print(f"Machine:         {platform.machine()}")
    print(f"Python:          {sys.version.replace(chr(10), ' ')}")

    print()
    print("=== Python packages ===")
    print(f"numpy:           {numpy.__version__}")
    print(f"scipy:           {scipy.__version__}")
    print(f"matplotlib:      {matplotlib.__version__}")
    print(f"Pillow:          {PIL.__version__}")
    print(f"scikit-learn:    {sklearn.__version__}")
    print(f"PyYAML:          {yaml.__version__}")


if __name__ == "__main__":
    main()
