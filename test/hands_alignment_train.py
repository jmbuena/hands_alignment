#!/usr/bin/python
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hands_alignment.src.hands_alignment import HandsAlignment
from pcr_framework.src.constants import Modes
from pcr_framework.src.composite import Composite


def parse_options():
    """
    Parse options from command line.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--anns-file', '-a', dest='anns_file', required=True,
                        help='Ground truth annotations file.')
    parser.add_argument('--experiment',
                        help='Experiment subdirectory under hands_alignment/experiments.')
    parser.add_argument('--experiment-config',
                        help='Path to an experiment config JSON file.')
    args, unknown = parser.parse_known_args()
    if not args.experiment and not args.experiment_config:
        parser.error('one of --experiment or --experiment-config is required')
    if args.experiment and args.experiment_config:
        parser.error('--experiment and --experiment-config are mutually exclusive')
    experiment_args = (
        ['--experiment', args.experiment]
        if args.experiment
        else ['--experiment-config', args.experiment_config]
    )
    anns_file = args.anns_file
    return experiment_args + unknown, anns_file


def main():
    """
    Hands alignment train script.
    """
    unknown, anns_file = parse_options()
    # Load computer vision components
    composite = Composite()
    sa = HandsAlignment('')
    composite.add(sa)

    composite.parse_options(unknown)
    composite.load(Modes.TRAIN)
    composite.train(anns_file, anns_file)


if __name__ == '__main__':
    main()
