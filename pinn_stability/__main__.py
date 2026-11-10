"""Run `python -m pinn_stability --help` from the release root."""
import argparse
import json

from .archive import STAGES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify file and raw-record hashes")
    commands.add_parser("fetch-data", help="Download hash-verified PDE reference arrays")
    analysis = commands.add_parser("analyse", help="Reproduce analysis from archived runs; no training")
    analysis.add_argument("--output", default="outputs/reproduced")
    smoke = commands.add_parser("smoke", help="Three tiny CPU runs; not benchmark evidence")
    smoke.add_argument("--output", default="outputs/smoke.json")
    training = commands.add_parser("run", help="Train from one portable archived run list")
    training.add_argument("--stage", required=True, type=int, choices=STAGES)
    training.add_argument("--runlist", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--limit", type=int)
    training.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.command == "verify":
        from .archive import verify
        print(json.dumps(verify(), indent=2))
    elif args.command == "fetch-data":
        from .data import fetch
        fetch()
    elif args.command == "analyse":
        from .reproduce import reproduce
        print(json.dumps(reproduce(args.output)["law"], indent=2))
    elif args.command == "smoke":
        from .training import smoke
        print(json.dumps(smoke(args.output), indent=2))
    else:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        from .training import run
        run(args.stage, args.runlist, args.output, args.limit, args.device)


if __name__ == "__main__":
    main()
