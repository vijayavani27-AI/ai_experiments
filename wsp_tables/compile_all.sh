#!/bin/bash
cd "$(dirname "$0")"
T=/home/user/data/tables
for spec in D19M:18750000 D37M:37500000 D75M:75000000 D300M:300000000 D600M:600000000; do
  n=${spec%%:*}; k=${spec##*:}
  [ -f $T/$n/syn.npz ] || OMP_NUM_THREADS=1 python3 compile_tables.py --tokens $k --out $T/$n
done
