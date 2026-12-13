"""Run the RTR-LLM adapter locally. No Discord connection or credentials."""

import argparse
import sys

from .model import DEMO, REPLY, Moderator, ReviewNeeded, download
from .task import ACTIONS


def run(args):
    if args.command == "fetch":
        download(args.offline)
        print("Model files verified.")
        return
    if args.command == "scan":
        from .leet import families

        hits = families(input("Message without speaker label > "))
        print("Disguised terms:", ", ".join(hits) or "none")
        return
    model = Moderator(args.offline)
    if args.command == "demo":
        for history, expected in DEMO:
            decision = model.score(history, REPLY)
            print(
                f"{history}\n{REPLY}\nRTR  {ACTIONS[decision]}    Reference  {ACTIONS[expected]}\n"
            )
    elif args.command == "review":
        history = input("Earlier context (optional) > ")
        latest = input("Latest message > ")
        decision = model.score(history, latest)
        if args.leet:
            from .leet import combine

            # The CLI accepts a single "Name: message" line. Pass content only
            # to the matcher so the speaker's name cannot trigger a check.
            _, sep, content = latest.partition(": ")
            result = combine(decision, content if sep else latest)
            print("Model:", ACTIONS[decision])
            print("Disguised terms:", ", ".join(result.matches) or "none")
            decision = result.action
        print("Recommendation:", ACTIONS[decision])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use only cached model files"
    )
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("fetch", help="Download and verify the weights without using a GPU")
    cmd.add_parser("demo", help="Run three fictional examples")
    cmd.add_parser("scan", help="Check for disguised terms locally without a GPU")
    review = cmd.add_parser("review", help="Review one exchange entered locally")
    review.add_argument(
        "--leet",
        action="store_true",
        help="Check disguised terms in the latest message",
    )
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        return
    except ReviewNeeded as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from None
    except (ImportError, RuntimeError, ValueError, OSError, EOFError) as exc:
        print(
            f"{type(exc).__name__}. Check the installation, cache and GPU. "
            "Use 'python -m rtr_llm fetch' to download the model first.",
            file=sys.stderr,
        )
        if isinstance(exc, RuntimeError) and str(exc).startswith(
            ("Use a CUDA GPU", "Checksum mismatch")
        ):
            print(exc, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
