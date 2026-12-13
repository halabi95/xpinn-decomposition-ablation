#!/bin/bash
#PBS -q SQUID
#PBS --group=hp260073
#PBS -l elapstim_req=30:00:00
#PBS -l cpunum_job=76
#PBS -l memsz_job=200gb
#PBS -j o
#PBS -o /sqfs/work/hp240004/z6b512/sr_revision/refcheck2.o
#PBS -V
# Two further mesh levels of the NACA 0012 Re = 10,000 SU2 reference (s = 0.25 and 0.125, original numerics), then
# every level (old and new) sampled onto the evaluation grid. CPU only. Writes sr_revision/refcheck2_out.tgz.
# With an MPI or OpenMP build of SU2 this takes about 2 to 3 hours; with a serial build about 20 hours.
# The original files in New_Files are only read, never written.
source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh
SRC=/sqfs2/cmc/1/home/z6b512/sphinx_3d_dev/sphinx_project/New_Files
WD=/sqfs/work/hp240004/z6b512/sr_revision
RC2=$WD/refcheck2
OUT=$WD/refcheck_out
ENVS=/sqfs/work/hp240004/z6b512/conda_env
S2=$ENVS/su2_env
SU2=$S2/bin/SU2_CFD
export OMP_NUM_THREADS=1
mkdir -p $OUT && cd $OUT
exec > >(tee -a $OUT/job2.log) 2>&1
echo "start $(date) on $(uname -n), $(nproc) cores"

PY=""
for E in pinn sphinx su2_env; do
  if $ENVS/$E/bin/python -c "import numpy, scipy" 2>/dev/null; then PY=$ENVS/$E/bin/python; break; fi
done
echo "python for sampling: ${PY:-none found (fields will not be sampled; histories still saved)}"
PYP=${PY:-python3}

MODE=serial
if ldd $SU2 2>/dev/null | grep -q libmpi && [ -x $S2/bin/mpiexec ]; then MODE=mpi
elif ldd $SU2 2>/dev/null | grep -q -E 'libgomp|libomp|libiomp'; then MODE=omp; fi
MPIOPT=""
if [ $MODE = mpi ] && $S2/bin/mpiexec --version 2>&1 | grep -q "Open MPI"; then MPIOPT="--bind-to none"; fi
echo "SU2 mode: $MODE $MPIOPT"

$PYP -u $RC2/su2_levels2.py prepare $SRC/naca0012_re10k $OUT > su2_prepare2.log 2>&1
cat su2_prepare2.log

run_level () {
  local name=$1 n=$2
  [ -f $OUT/su2_$name/mesh.su2 ] || { echo "$name: no mesh, skipped"; return; }
  cd $OUT/su2_$name
  case $MODE in
    mpi) ( conda activate $S2 && $S2/bin/mpiexec $MPIOPT -n $n $SU2 run.cfg > su2.log 2>&1 ) ;;
    omp) ( conda activate $S2 && $SU2 -t $n run.cfg > su2.log 2>&1 ) ;;
    *)   ( conda activate $S2 && $SU2 run.cfg > su2.log 2>&1 ) ;;
  esac
  if ! grep -q "Exit Success" su2.log && [ $MODE != serial ]; then
    echo "$name: $MODE run failed, running serially instead $(date)"
    mv su2.log su2_${MODE}_failed.log
    sed -i 's/^ITER=.*/ITER= 6000/' run.cfg
    ( conda activate $S2 && $SU2 run.cfg > su2.log 2>&1 )
  fi
  echo "$name done $(date): $(grep -c 'Exit Success' su2.log) success line(s)"
}
# wait on these two PIDs only: a bare wait would also wait for the tee above (bash 5) and never return
run_level s025 24 & P1=$!
run_level s0125 48 & P2=$!
wait $P1 $P2
echo "levels done $(date)"

cd $OUT
if [ -n "$PY" ]; then $PY -u $RC2/su2_levels2.py sample $OUT > su2_sample2.log 2>&1; cat summary2.txt; fi
cd $WD
tar czf refcheck2_out.tgz -C $WD $(ls -d refcheck_out/summary2.txt refcheck_out/su2_sample2.log refcheck_out/su2_prepare2.log refcheck_out/samples2 2>/dev/null) \
  refcheck_out/job2.log $(cd $WD && ls refcheck_out/su2_s025/{su2.log,history.csv,surface_flow.csv,run.cfg} \
  refcheck_out/su2_s0125/{su2.log,history.csv,surface_flow.csv,run.cfg} refcheck_out/su2_*/su2_*_failed.log 2>/dev/null)
ls -la refcheck2_out.tgz
echo "end $(date)"
