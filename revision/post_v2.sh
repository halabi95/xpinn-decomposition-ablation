#!/bin/bash
#PBS -q SQUID
#PBS --group=hp260073
#PBS -l elapstim_req=04:00:00
#PBS -l cpunum_job=76
#PBS -l memsz_job=120gb
#PBS -j o
#PBS -o /sqfs/work/hp240004/z6b512/sr_revision/post_v2.o
#PBS -V
# Post-processing of the 75 Re = 10,000 reruns on the converged reference (CPU only). Writes sr_revision/re10k_v2_post.tgz.
source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh
conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx
export OMP_NUM_THREADS=8
cd /sqfs/work/hp240004/z6b512/sr_revision
R=results_re10k_v2
echo "start $(date)"
python3 collect.py $R --csv re10k_v2.csv > collect_v2.txt
for p in base__re10k single__re10k offq__re10k offqov__re10k nnstrict__re10k uv__re10k uvnoise2__re10k nonut__re10k uvstrict__re10k single128__re10k; do
  python3 -u offline/evaluate_saved.py $R $p
done > eval_v2.log 2>&1
echo "surfaces $(ls $R/*/surface.csv | wc -l) $(date)"
python3 -u offline/post4.py $R base__ single__ offq__ offqov__ nnstrict__ uv__ uvnoise2__ nonut__ uvstrict__ single128__ > post4_v2.csv 2> post4_v2.err
python3 offline/loss_history.py $R > loss_history_v2.csv
python3 -u re10k_v2/rbf_re10k.py 3 > rbf_v2.txt 2>&1
python3 -u re10k_v2/su2_offset_check.py > su2_offset_v2.txt 2>&1
tar czf re10k_v2_post.tgz re10k_v2.csv collect_v2.txt eval_v2.log post4_v2.csv post4_v2.err loss_history_v2.csv rbf_v2.txt \
  su2_offset_v2.txt su2_offset_v2.csv $R/*/surface.csv $R/base__re10k__*__s42/metrics*.npz \
  cases/naca0012_re10k/naca0012_re10k_aoa5_reference.npz
ls -la re10k_v2_post.tgz
echo "end $(date)"
