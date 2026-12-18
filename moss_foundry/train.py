"""Foundry CLI with its original manual hardware defaults."""
from moss_core.engine import (compute_lr_mult, epoch_order, replay_sample_stream, train,
                              update_step, validate_runtime_args)
from moss_core.recipe import parse_args as resolve


def parse_args(argv=None):
    return resolve(argv, auto=False)


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
