"""Command-line entry point for RadioProof."""

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="radioproof")
    parser.add_argument("--smoke", action="store_true", help="request a short run")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify-data", "prepare", "train", "prune", "export", "bounds", "report"):
        commands.add_parser(name)
    args = parser.parse_args()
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
    print("not implemented yet")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
