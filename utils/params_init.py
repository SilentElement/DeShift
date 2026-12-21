"""Legacy main.py flags on top of the shared DeShift argument parser."""

import argparse

from runner import build_parser


def get_args(argv=None):
    parser = build_parser()
    legacy = parser.add_argument_group("Legacy point-backbone options")
    for name in ('d_model', 'n_heads', 'e_layers', 'factor'):
        legacy.add_argument('--' + name, type=int, default=argparse.SUPPRESS)
    legacy.add_argument('--channel_independence', type=bool, default=False)
    legacy.add_argument('--inverse', action='store_true')
    legacy.add_argument('--class_strategy', default='projection')

    args = parser.parse_args(argv)
    for name in ('d_model', 'n_heads', 'e_layers', 'd_layers', 'factor'):
        if not hasattr(args, name):
            setattr(args, name, getattr(args, name + '_c'))
    return args
