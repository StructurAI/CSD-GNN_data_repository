"""Run the structural-preconditioning example from one command-line entry point."""

import argparse
import subprocess
import sys
import unittest
from pathlib import Path

from config import HERE, SETTINGS, TIMING


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tasks = {
        "run": "Run the experiment and plot results for each selected split (default).",
        "all": "Run all three splits, then generate the geometry and distribution figures.",
        "experiment": "Compute conditioning and PCG tables.",
        "plot": "Plot solver results from existing tables.",
        "geometry": "Draw the selected structures from each packaged dataset.",
        "data-shift": "Compare the three input distributions before screening.",
        "verify": "Check the packaged inputs, figures and reference results.",
        "prepare": "Rebuild the input package from the repository data and sample indices.",
        "test": "Run the package regression tests.",
    }
    for name, description in tasks.items():
        command = commands.add_parser(name, help=description, description=description)
        if name in {"run", "experiment", "plot"}:
            splits = list(SETTINGS["datasets"])
            command.add_argument("--split", choices=splits, nargs="+", default=splits)
        if name in {"run", "all", "experiment"}:
            command.add_argument(
                "--gpu-clock-mhz", type=int, nargs=2, metavar=("MIN", "MAX"),
                help="Require a GPU core clock range for every method. Resets to "
                     "driver defaults afterwards. Requires NVML clock permissions.",
            )
        if name in {"run", "all", "experiment", "plot", "geometry", "data-shift"}:
            command.add_argument("--output-root", type=Path, default=HERE,
                                 help="Result directory (default: the example directory).")

    # Preserve the original invocation with no command or with split/output options.
    if not argv or (argv[0].startswith("-") and argv[0] not in {"-h", "--help"}):
        argv = ["run", *argv]
    args = parser.parse_args(argv)
    if getattr(args, "gpu_clock_mhz", None) is not None:
        low, high = args.gpu_clock_mhz
        if not 0 < low <= high:
            parser.error("--gpu-clock-mhz requires 0 < MIN <= MAX")
    if hasattr(args, "output_root"):
        args.output_root = args.output_root.resolve()
    if hasattr(args, "split"):
        args.split = list(dict.fromkeys(args.split))
    return args


def run_stage(command, output_root, *options):
    subprocess.run(
        [sys.executable, "-u", str(HERE / "run_pipeline.py"), command,
         "--output-root", str(output_root), *options],
        cwd=HERE, check=True,
    )


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command in {"run", "all"}:
        splits = SETTINGS["datasets"] if args.command == "all" else args.split
        options = (["--gpu-clock-mhz", *map(str, args.gpu_clock_mhz)]
                   if args.gpu_clock_mhz else [])
        for split in splits:
            run_stage("experiment", args.output_root, "--split", split, *options)
            run_stage("plot", args.output_root, "--split", split)
        if args.command == "all":
            for stage in ("geometry", "data-shift"):
                run_stage(stage, args.output_root)
    elif args.command == "experiment":
        from Scr.expriments.experiment import run_experiments

        run_experiments(args.split, args.output_root,
                        gpu_clock_mhz=args.gpu_clock_mhz or TIMING["gpu_clock_mhz"])
    elif args.command == "plot":
        from Scr.expriments.plotters import plot_split

        for split in args.split:
            plot_split(split, args.output_root)
    elif args.command == "geometry":
        from Scr.expriments.plot_sample_geometry import plot_sample_geometry

        plot_sample_geometry(args.output_root)
    elif args.command == "data-shift":
        from Scr.expriments.plot_data_shift import plot_data_shift

        plot_data_shift(args.output_root)
    elif args.command == "verify":
        from Scr.expriments.verify_reference import verify_reference

        verify_reference()
    elif args.command == "prepare":
        from Scr.expriments.prepare_cases import prepare_cases
        prepare_cases()
    elif args.command == "test":
        suite = unittest.defaultTestLoader.discover(str(HERE / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
