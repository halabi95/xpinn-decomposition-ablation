#!/bin/bash
#PBS -q SQUID-H
#PBS --group=hp260073
#PBS -l elapstim_req=01:00:00
#PBS -l gpunum_job=1
#PBS -l memsz_job=20gb
#PBS -j o
#PBS -o /sqfs/work/hp240004/z6b512/sr_revision/post4_job.o
#PBS -V
# Final loss components of the saved networks (Reviewer 2, point 5) and the SQUID software versions for Methods.
source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh
conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx
cd /sqfs/work/hp240004/z6b512/sr_revision
python3 -c "import torch,sys,platform; print(platform.platform(),'| Python',sys.version.split()[0],'| torch',torch.__version__,'| CUDA',torch.version.cuda,'|',torch.cuda.get_device_name(0))" > env_squid.txt
python3 -u offline/loss_components.py results_rev base__ single__ offq__ offqov__ lam1__ lam100__ nonut__ > loss_squid.csv
python3 -u offline/loss_components.py results_local nnstrict__ single128__ > loss_local.csv
echo done
