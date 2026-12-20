#!/bin/bash
# Revision 3: copy of ~/IndoorFL/rev2 into ~/IndoorFL/rev3 (run3, rev and rev2 are not touched);
# notebooks truncated after the section 22 setup cell, plus the rev3 cell (section 24).
cd ~/IndoorFL
for n in DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc; do
  [ -d rev3/$n ] || cp -a rev2/$n rev3/$n
done
LOG=~/IndoorFL/progreso_rev3.log
CELL=${CELL:-rev3_cell.py}
SUF=${SUF:-rev3}
for n in ${DSETS:-DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc}; do
 ( cd rev3/$n && CELL=$CELL SUF=$SUF ~/IndoorFL/venv_skl/bin/python - $n <<'PY'
import json, sys, os
n = sys.argv[1]
nb = json.load(open(n + '_rev.ipynb'))
i = [i for i, c in enumerate(nb['cells']) if 'REV_PARTES = os.environ' in ''.join(c['source'])][0]
nb['cells'] = nb['cells'][:i + 1] + [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                                     'source': open('../code/' + os.environ['CELL']).read().splitlines(True)}]
json.dump(nb, open(n + '_' + os.environ['SUF'] + '.ipynb', 'w'))
PY
 echo "$(date -Is) START $n $SUF" >> $LOG
 REV_PARTES=none REV3_PARTES=${R3P:-E1,E3,X} CUDA_VISIBLE_DEVICES=${GPU:-0} N_JOBS=${NJ:-2} ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute \
   --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=skl110 --output ${n}_${SUF}_executed.ipynb ${n}_${SUF}.ipynb > nbconvert_${SUF}.log 2>&1
 echo "$(date -Is) END $n $SUF exit=$?" >> $LOG ) &
done
wait
echo "$(date -Is) ALL DONE $SUF" >> $LOG
