#!/bin/bash
cd ~/IndoorFL/rev
for n in DLULIB SODIndoorLoc TUJI TUT UJIIndoorLoc; do
 ( cd $n && ~/IndoorFL/venv_skl/bin/python - $n <<'PY'
import json,sys
n=sys.argv[1]
nb=json.load(open(n+'_rev.ipynb'))
i=[i for i,c in enumerate(nb['cells']) if 'REV_PARTES = os.environ' in ''.join(c['source'])][0]
nb['cells']=nb['cells'][:i+1]+[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':open('../code/mcw_cell.py').read().splitlines(True)}]
json.dump(nb,open(n+'_mcw1.ipynb','w'))
PY
 REV_PARTES=none CUDA_VISIBLE_DEVICES=0 N_JOBS=2 ~/IndoorFL/venv_skl/bin/python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=skl110 --output ${n}_mcw1_executed.ipynb ${n}_mcw1.ipynb > nbconvert_mcw1.log 2>&1; echo "$(date -Is) END $n exit=$?" >> ~/IndoorFL/progreso_mcw1.log ) &
done
wait; echo ALL DONE >> ~/IndoorFL/progreso_mcw1.log
