#!/usr/bin/env python3
"""Print the timings saved in CELLS.json for unbatched starting-node triangle attention without a mask."""

import argparse
import json
import os

TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CELLS.json")


def show():
    with open(TABLE) as fh:
        d = json.load(fh)
    for c in d["cells"]:
        k = c["key"]
        if k["grid"] in ("primary",) or (k["mask"] == "none" and k["node"] == "start" and k["B"] == 1):
            if k["mask"] == "none" and k["node"] == "start":
                rt = c.get("ratio", {})
                print(
                    "  cc %s %s H%d D%d N=%-5d S=%-5d route %-8s pkg %8s ms  k2b x%-6s"
                    % (
                        k["cc"], k["dtype"], k["H"], k["D"], k["N"], k["S"], c["route"],
                        c["ms"].get("pkg"), rt.get("ours_k2b_over_pkg"),
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["show"])
    parser.parse_args()
    show()
