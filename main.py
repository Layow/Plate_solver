"""
main.py – Entry point for the axisymmetric plate solver.

Usage
-----
    python main.py               # run all plots, display interactively
    python main.py --save        # additionally save PNGs to outputs/
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from plate_solver.plots import plot_all


def main():
    parser = argparse.ArgumentParser(
        description='Axisymmetric laminated plate solver (Si + Piezo)')
    parser.add_argument('--save', action='store_true',
                        help='Save plots as PNG files to outputs/')
    args = parser.parse_args()

    save_dir = 'outputs' if args.save else None
    plot_all(save_dir=save_dir)


if __name__ == '__main__':
    main()
