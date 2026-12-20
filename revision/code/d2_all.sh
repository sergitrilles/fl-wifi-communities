#!/bin/bash
# one stream per dataset; the four new partition seeds run one after another
cd ~/IndoorFL/rev_d2
for n in ${DSETS:-DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc}; do
 (
  for s in ${SEEDS:-7 2024 123 999}; do
   d=${n}_s$s
   mkdir -p $d && cd $d
   [ -d dataset ] || cp -r ~/IndoorFL/run3/$n/dataset dataset
   [ -f $n.ipynb ] || ~/IndoorFL/venv_skl/bin/python ~/IndoorFL/rev/code/build_d2.py ~/IndoorFL/run3/$n/$n.ipynb $n.ipynb
   T=$(ls -d ~/IndoorFL/run3/$n/results/$n/pipeline_integrado/*/tuning | head -1)
   echo "$(date -Is) START $d" >> ~/IndoorFL/progreso_d2.log
   SPLIT_SEED=$s TUNING_FROM=$T CUDA_VISIBLE_DEVICES=0 N_JOBS=2 ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=skl110 --output ${n}_executed.ipynb $n.ipynb > nbconvert.log 2>&1
   echo "$(date -Is) END $d exit=$?" >> ~/IndoorFL/progreso_d2.log
   cd ..
  done
 ) &
done
wait
echo "$(date -Is) ALL DONE" >> ~/IndoorFL/progreso_d2.log
