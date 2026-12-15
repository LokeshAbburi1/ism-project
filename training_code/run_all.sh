#!/bin/bash
cd "$(dirname "$0")"
env/bin/python train.py > train.log 2>&1 && env/bin/python evaluate.py > eval.log 2>&1
