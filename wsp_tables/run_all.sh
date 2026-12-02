#!/bin/bash
# Full experiment queue. Runs are sequential: the machine has 4 CPU cores and no GPU.
set -x
cd "$(dirname "$0")"
T=/home/user/data/tables
R=/home/user/data/runs
RES=/home/user/data/results
mkdir -p $R $RES
while pgrep -f "train.py --name base_d128" >/dev/null; do sleep 10; done
run() { name=$1; shift; [ -f $R/$name.pt ] || python3 train.py --name $name --tokens 30e6 "$@" > $R/$name.log 2>&1; }
# Experiment A: the same backbone with / without tables
run base_d128 --d 128 --h 4
run table_d128 --d 128 --h 4 --tables $T/D150M
# tables from more text (for Experiment B)
for spec in D300M:300000000 D600M:600000000; do
  n=${spec%%:*}; k=${spec##*:}
  [ -f $T/$n/syn.npz ] || python3 compile_tables.py --tokens $k --out $T/$n > $T/$n.log 2>&1
done
# Experiment C (knowledge editing) and B (table scaling) on the trained table model
[ -f $RES/exp_c.done ] || (python3 exp_c.py > $RES/exp_c.log 2>&1 && touch $RES/exp_c.done)
# Experiment A continued: baseline size sweep, small-table control, larger table model
run base_d96 --d 96 --h 4
run base_d192 --d 192 --h 6
run base_d256 --d 256 --h 8
run table_d128_D19M --d 128 --h 4 --tables $T/D19M
run table_d192 --d 192 --h 6 --tables $T/D150M
python3 exp_b.py > $RES/exp_b.log 2>&1
python3 evaluate.py $R/base_d96.pt $R/base_d128.pt $R/base_d192.pt $R/base_d256.pt $R/table_d128.pt $R/table_d128_D19M.pt $R/table_d192.pt > $RES/ppl.log 2>&1
touch $RES/ALL_DONE
# --- appended: tuned weight-editing baselines, analysis, key-quality probe across model sizes
python3 exp_c_tune.py > $RES/exp_c_tune.log 2>&1
python3 analysis.py > $RES/analysis.log 2>&1
for m in base_d96 base_d128 base_d192 base_d256 table_d128 table_d128_D19M table_d192; do THREADS=4 python3 key_probe.py $R/$m.pt >> $RES/key_probe.log 2>&1; done
touch $RES/ALL_DONE2
# --- appended: a larger baseline so the sweep brackets the table model
# (dropped for time) run base_d384 --d 384 --h 8
python3 evaluate.py $R/base_d384.pt >> $RES/ppl.log 2>&1
THREADS=4 python3 key_probe.py $R/base_d384.pt >> $RES/key_probe.log 2>&1
touch $RES/ALL_DONE3
