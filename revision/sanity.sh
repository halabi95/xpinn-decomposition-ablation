#!/bin/bash
# Login-node check: every script/option combination in a run list, 2 epochs, CPU, one at a time.
# usage: ./sanity.sh tier1.txt      (about 1 min per line; uses one representative seed per experiment/case/config)
ROOT=$(cd "$(dirname "$0")" && pwd); LIST=$1; mkdir -p $ROOT/sanity; 
grep "__s42 " $LIST | while IFS='|' read -r TAG CDIR SCRIPT WALL ARGS; do
  TAG=$(echo $TAG); CDIR=$(echo $CDIR); SCRIPT=$(echo $SCRIPT); ARGS=$(echo $ARGS)
  cd $ROOT/cases/$CDIR
  [[ "$SCRIPT" == *single* ]] && ARGS="$ARGS --width 64"   # code-path check only; full width needs GPU memory
  if CUDA_VISIBLE_DEVICES="" timeout 900 python3 $SCRIPT $ARGS --n-epochs 2 --output-dir $ROOT/sanity/$TAG > $ROOT/sanity/$TAG.log 2>&1 \
     && ls $ROOT/sanity/$TAG/metrics*.npz >/dev/null 2>&1; then echo "PASS $TAG"; else echo "FAIL $TAG  (see sanity/$TAG.log)"; fi
done
