#!/bin/bash
#PBS -q SQUID
#PBS --group=hp260073
#PBS -l elapstim_req=12:00:00
#PBS -l cpunum_job=8
#PBS -l memsz_job=64gb
#PBS -j o
#PBS -o /sqfs/work/hp240004/z6b512/sr_revision/refcheck.o
#PBS -V
# Reference-solution checks for Reviewer 2, point 3 (CPU only, no GPU):
#   cylinder Re 40 (FEniCS, sphinx env): four meshes, coarse to finest
#   NACA 0012 Re 1,000 (FEniCS, sphinx env): coarse, original and fine meshes
#   NACA 0012 Re 10,000 (SU2 8.3, su2_env): original mesh and settings again, the same recipe regenerated, a coarse and
#   a fine mesh, then ten short continuations of the original run
# The original files in New_Files are only read, never written.
source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh
conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx
export OMP_NUM_THREADS=1
SRC=/sqfs2/cmc/1/home/z6b512/sphinx_3d_dev/sphinx_project/New_Files
RC=/sqfs/work/hp240004/z6b512/sr_revision/refcheck
OUT=/sqfs/work/hp240004/z6b512/sr_revision/refcheck_out
S2=/sqfs/work/hp240004/z6b512/conda_env/su2_env
mkdir -p $OUT && cd $OUT
echo "start $(date)"
{ python3 -c "import dolfin, sys; print('python', sys.version.split()[0], '| dolfin', dolfin.__version__)"
  ls -la $S2/bin/SU2_CFD; uname -n; nproc; } > env_refcheck.txt 2>&1

HAVE_SU2=0; [ -x $S2/bin/SU2_CFD ] && HAVE_SU2=1
if [ $HAVE_SU2 = 1 ]; then
  python3 -u $RC/su2_levels.py prepare $SRC/naca0012_re10k $OUT > su2_prepare.log 2>&1
  for L in coarse medium medium_regen fine; do
    ( conda activate $S2 && cd $OUT/su2_$L && SU2_CFD run.cfg > su2.log 2>&1 ) &
  done
else
  echo "SU2_CFD not found in $S2: SU2 part skipped" | tee -a env_refcheck.txt
fi
( for L in 0 1 2 3; do python3 -u $RC/cyl_levels.py $L $OUT > cyl_L$L.log 2>&1; done ) &
for L in 0 1 2; do python3 -u $RC/naca1k_levels.py $L $OUT > naca1k_L$L.log 2>&1; done
wait
echo "levels done $(date)"
if [ $HAVE_SU2 = 1 ]; then
  ( conda activate $S2 && SU2_CFD=$S2/bin/SU2_CFD python3 -u $RC/su2_levels.py segments $OUT/su2_medium 10 200 > su2_segments.log 2>&1 )
fi
mkdir -p orig
cp $SRC/naca0012_re10k/flow.vtu $SRC/naca0012_re10k/surface_flow.vtu $SRC/naca0012_re10k/naca0012_su2_postprocess.py \
   $SRC/naca0012_re10k/extract_nu_t.py orig/
cd /sqfs/work/hp240004/z6b512/sr_revision
tar czf refcheck_out.tgz --exclude='*.dat' --exclude='*.su2' refcheck_out && ls -la refcheck_out.tgz
echo "end $(date)"
