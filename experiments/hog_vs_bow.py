"""Experiment: HOG versus bag-of-words features -- NOT AVAILABLE.

IJCV 2013, Section 4 contrasts the two feature families ("Two types of features
are dominant in object recognition: histograms of oriented gradients (HOG) [8]
and bag-of-words [7, 27]") and Section 5 compares against the HOG-based
part-based model of Felzenszwalb et al.

This repository implements the **bag-of-words** side in full (Phases 7-10).  It
does **not** implement HOG, and the comparison in the paper is against a
published detector (the DPM of Felzenszwalb et al.), not against a HOG variant of
this pipeline.

Rather than fabricate a comparison, this script fails with an explanation.  To
make it real, one would have to either

* implement a HOG descriptor and a HOG-based detector here (a substantial
  addition, and a different paper's method), or
* obtain published DPM detections for VOC 2007 and compare AP tables --
  which is a *results comparison*, not an experiment this pipeline can run.

See :mod:`experiments.compare_to_paper` for the framework that compares this
repository's numbers with published ones.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    print(__doc__)
    print("STATUS: not implemented -- see the explanation above.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
