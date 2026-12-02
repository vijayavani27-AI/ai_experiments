#!/bin/bash
set -x
cd "$(dirname "$0")"
R=/home/user/data/runs; RES=/home/user/data/results
python3 analysis.py > $RES/analysis.log 2>&1
python3 exp_c_tune.py > $RES/exp_c_tune.log 2>&1
for m in base_d96 base_d128 base_d192 base_d256 table_d128 table_d128_D19M table_d192; do python3 key_probe.py $R/$m.pt >> $RES/key_probe.log 2>&1; done
[ -f $R/base_d384.pt ] || python3 train.py --name base_d384 --tokens 30e6 --d 384 --h 8 > $R/base_d384.log 2>&1
python3 evaluate.py $R/base_d384.pt >> $RES/ppl.log 2>&1
python3 key_probe.py $R/base_d384.pt >> $RES/key_probe.log 2>&1
touch $RES/ALL_DONE3
