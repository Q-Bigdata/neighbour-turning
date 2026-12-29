"""Replay the score-based figures, LaTeX tables and Source Data from archived results."""

import argparse
import shutil
from pathlib import Path

from run_all import HERE, prepare_output, run


def main(work_dir, suppfig2=None):
    work = prepare_output(work_dir)
    tables = work / "tables"
    figures = work / "figures"
    shutil.copytree(HERE / "results", tables)

    run(["summarise.py", tables])
    run(["make_tables.py", tables, tables / "recording_totals.csv", tables / "tex"])
    run(["make_figures.py", tables, work / "sim", figures, "Fig1,Fig2,Fig3,Fig4,SuppFig1,SuppFig3"])
    if suppfig2 is not None:
        shutil.copyfile(suppfig2, figures / "SuppFig2.png")
    run(["make_source_data.py", tables, tables / "suppfig2_timeseries.csv", work / "Source_Data.xlsx"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", help="Empty directory for regenerated outputs")
    parser.add_argument("--suppfig2", type=Path, help="Optional archived Supplementary Fig. 2 PNG")
    args = parser.parse_args()
    if args.suppfig2 is not None and not args.suppfig2.is_file():
        parser.error("--suppfig2 must point to an existing PNG")
    main(args.work_dir, args.suppfig2)
