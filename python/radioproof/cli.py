"""Command-line entry point for RadioProof."""

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="radioproof")
    parser.add_argument("--smoke", action="store_true", help="request a short run")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export-lean", help="generate the Lean baseline from the INT8 model")
    trajectory = commands.add_parser("trajectory", help="run Phase 8 from the frozen pruning log")
    trajectory.add_argument("--summarize", action="store_true", help="use completed verification runs")
    for name in ("verify-data", "prepare", "train", "prune", "export", "bounds", "report"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.command == "report":
        from .report import report

        print(json.dumps(report(smoke=args.smoke), indent=2))
        return
    if args.smoke and args.command in ("export-lean", "bounds"):
        from .trajectory import sources, verify

        row = {"step": 0, "channels": [32] * 4, "smoke": True}
        path, source = next(iter(sources(row).items()))
        if args.command == "export-lean":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8", newline="\n")
            print(path)
        else:
            if path.read_text(encoding="utf-8") != source:
                raise ValueError("Regenerate the smoke model with --smoke export-lean")
            print(json.dumps(verify(row)["lean_widths"]))
        return
    if args.command == "trajectory":
        from .trajectory import run_trajectory, summarize

        if args.summarize and args.smoke:
            parser.error("--summarize requires the full trajectory")
        if args.summarize:
            summarize()
        else:
            run_trajectory(smoke=args.smoke)
        return
    if args.command == "prune":
        from .prune import prune

        prune(smoke=args.smoke)
        return
    if args.command == "bounds":
        from .bounds import generate_proofs

        print(json.dumps(generate_proofs(), indent=2))
        return
    if args.command == "export-lean":
        from .export import export_lean

        print(export_lean())
        return
    if args.command == "export":
        from .export import export_model

        if not export_model(smoke=args.smoke):
            raise SystemExit(1)
        return
    if args.command == "train":
        from .train import train

        train(smoke=args.smoke)
        return
    if args.command == "prepare":
        from .data import prepare_data

        print(json.dumps(prepare_data(smoke=args.smoke), indent=2))
        return
    if args.command == "verify-data":
        from .data import verify_data

        summary = verify_data()
        print(json.dumps(summary, indent=2))
        if not summary["valid"]:
            raise SystemExit(1)
        return
    parser.error("unknown command")


if __name__ == "__main__":
    main()
