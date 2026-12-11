"""Forward the frozen C5 protocol to the E4 evaluator without editing C5."""
import argparse
from pathlib import Path
import rev09x6c5_ood_validation_v1 as c5


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode')
    parser.add_argument('--protocol', type=Path)
    args, _ = parser.parse_known_args()

    if args.mode not in ('fv', 'cfo'):
        c5.main()
        return
    if args.protocol is None or not args.protocol.is_file():
        parser.error('Existing --protocol file required')

    original_run = c5.e4.run

    def run_with_protocol(config):
        config.protocol = args.protocol
        return original_run(config)

    c5.e4.run = run_with_protocol
    try:
        c5.main()
    finally:
        c5.e4.run = original_run


if __name__ == '__main__':
    main()
