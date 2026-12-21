"""Compatibility entry point for older point-backbone experiments."""

from runner import run
from utils.params_init import get_args


if __name__ == '__main__':
    run(get_args())
