"""Command-line entry point for RadioProof."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="radioproof")
    parser.add_argument("--smoke", action="store_true", help="request a short run")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify-data", "prepare", "train", "prune", "export", "bounds", "report"):
        commands.add_parser(name)
    parser.parse_args()
    print("not implemented yet")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
