#!/bin/bash
# E4: copies of the D2 partitions of TUJI and UJIIndoorLoc into ~/IndoorFL/rev3/d2 (rev_d2 is not touched).
# Needs rev3/familias_elegidas.json (families chosen with seed 42, from the X part of rev3_cell.py).
cd ~/IndoorFL/rev3
mkdir -p d2
LOG=~/IndoorFL/progreso_rev3.log
for n in ${DSETS:-TUJI UJIIndoorLoc}; do
 (
  for s in ${SEEDS:-7 2024 123 999}; do
   d=${n}_s$s
   [ -d d2/$d ] || cp -a ~/IndoorFL/rev_d2/$d d2/$d
   cd d2/$d
   ~/IndoorFL/venv_skl/bin/python ~/IndoorFL/rev3/code/build_e4.py $n.ipynb ~/IndoorFL/run3/$n/$n.ipynb ~/IndoorFL/rev3/code/e4_cell.py ${n}_e4.ipynb
   T=$(ls -d ~/IndoorFL/run3/$n/results/*/pipeline_integrado/*/tuning | head -1)
   echo "$(date -Is) START E4 $d" >> $LOG
   FAMS_JSON=~/IndoorFL/rev3/familias_elegidas.json SPLIT_SEED=$s TUNING_FROM=$T CUDA_VISIBLE_DEVICES=${GPU:-0} N_JOBS=2 \
     ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
     --ExecutePreprocessor.kernel_name=skl110 --output ${n}_e4_executed.ipynb ${n}_e4.ipynb > nbconvert_e4.log 2>&1
   echo "$(date -Is) END E4 $d exit=$?" >> $LOG
   cd ../..
  done
 ) &
done
wait
echo "$(date -Is) ALL DONE E4" >> $LOG
