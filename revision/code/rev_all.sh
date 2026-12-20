#!/bin/bash
cd ~/IndoorFL/rev
for n in ${DSETS:-DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc}; do
 ( cd $n && echo "$(date -Is) START $n" >> ~/IndoorFL/progreso_rev.log && CUDA_VISIBLE_DEVICES=0 N_JOBS=2 ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=skl110 --output ${n}_rev_executed.ipynb ${n}_rev.ipynb > nbconvert_rev.log 2>&1; echo "$(date -Is) END $n exit=$?" >> ~/IndoorFL/progreso_rev.log ) &
done
wait
echo "$(date -Is) ALL DONE" >> ~/IndoorFL/progreso_rev.log
