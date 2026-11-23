"""Run the BAF assignment pipeline end-to-end. Usage: python train.py"""
from pathlib import Path
from baf_pipeline import run_all

if __name__ == '__main__':
    run_all(Path(__file__).resolve().parent)
