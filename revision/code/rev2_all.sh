#!/bin/bash
# Revision 2: copy of ~/IndoorFL/rev (cached results of the final run + section 22) into ~/IndoorFL/rev2,
# notebooks truncated after the section 22 setup cell, plus the rev2 cell. run3 and rev are not touched.

cd ~/IndoorFL
if [ ! -d rev2/UJIIndoorLoc ]; then
  mkdir -p rev2
  for n in DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc; do cp -a rev/$n rev2/$n; done
fi
mkdir -p rev2/code
LOG=~/IndoorFL/progreso_rev2.log
CELL=${CELL:-rev2_cell.py}      # rev2b_cell.py for the extended-vs-reference bootstrap
SUF=${SUF:-rev2}
for n in ${DSETS:-DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc}; do
 ( cd rev2/$n && CELL=$CELL SUF=$SUF ~/IndoorFL/venv_skl/bin/python - $n <<'PY'
import json, sys, os
n = sys.argv[1]
nb = json.load(open(n + '_rev.ipynb'))
i = [i for i, c in enumerate(nb['cells']) if 'REV_PARTES = os.environ' in ''.join(c['source'])][0]
nb['cells'] = nb['cells'][:i + 1] + [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                                     'source': open('../code/' + os.environ['CELL']).read().splitlines(True)}]
json.dump(nb, open(n + '_' + os.environ['SUF'] + '.ipynb', 'w'))
PY
 echo "$(date -Is) START $n $SUF" >> $LOG
 REV_PARTES=none REV2_PARTES=${R2P:-1,2,3,X} CUDA_VISIBLE_DEVICES=${GPU:-0} N_JOBS=${NJ:-2} ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute \
   --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=skl110 --output ${n}_${SUF}_executed.ipynb ${n}_${SUF}.ipynb > nbconvert_${SUF}.log 2>&1
 echo "$(date -Is) END $n $SUF exit=$?" >> $LOG ) &
done
wait
echo "$(date -Is) ALL DONE" >> $LOG
