#!/bin/bash
# usage: ./submit2.sh LIST [--dry] [--only TAG_PREFIX] [--force] [--queue SQUID|SQUID-H] [--results DIR]
# Same as submit.sh, plus --results (default results_rev): the folder in sr_revision that receives the runs.
# Writes one PBS script per run to jobs/ and submits it. Skips runs whose
# metrics file already exists, so re-running the command resubmits only missing runs.
LIST=$1; shift; DRY=0; ONLY=""; FORCE=0; QUEUE=SQUID; RES=results_rev
while [ $# -gt 0 ]; do case $1 in --dry) DRY=1;; --only) ONLY=$2; shift;; --force) FORCE=1;; --queue) QUEUE=$2; shift;; --results) RES=$2; shift;; esac; shift; done
ROOT=$(cd "$(dirname "$0")" && pwd); mkdir -p $ROOT/jobs $ROOT/$RES
n=0
while IFS='|' read -r TAG CDIR SCRIPT WALL ARGS; do
  TAG=$(echo $TAG); CDIR=$(echo $CDIR); SCRIPT=$(echo $SCRIPT); WALL=$(echo $WALL); ARGS=$(echo $ARGS)
  [ -z "$TAG" ] && continue
  [ -n "$ONLY" ] && [[ "$TAG" != $ONLY* ]] && continue
  OUT=$ROOT/$RES/$TAG
  if ls $OUT/metrics*.npz >/dev/null 2>&1; then echo "done   $TAG"; continue; fi
  if [ -f $OUT/.queued ] && [ $FORCE -eq 0 ]; then echo "queued already  $TAG  (use --force to resubmit)"; continue; fi
  mkdir -p $OUT
  JOBF=$ROOT/jobs/${RES}__$TAG.sh
  cat > $JOBF << JOB
#!/bin/bash
#PBS -N ${TAG:0:60}
#PBS -q $QUEUE
#PBS --group=hp260073
#PBS -l elapstim_req=${WALL}:00:00
#PBS -l gpunum_job=1
#PBS -l memsz_job=20gb
#PBS -j o
#PBS -o $OUT/job.o
#PBS -V
source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh
conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx
cd $ROOT/cases/$CDIR
python3 -u $SCRIPT $ARGS --n-epochs 100000 --output-dir $OUT
JOB
  if [ $DRY -eq 1 ]; then echo "dry    $TAG"; else qsub $JOBF && touch $OUT/.queued && echo "queued $TAG"; fi
  n=$((n+1))
done < $LIST
echo "$n job(s) $( [ $DRY -eq 1 ] && echo written || echo submitted )"
