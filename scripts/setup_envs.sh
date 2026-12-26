#!/bin/bash
# Builds the two project environments. Run detached: setsid nohup bash setup_envs.sh > ../logs/setup_envs.log 2>&1 &
set -x
source ~/anaconda3/etc/profile.d/conda.sh
# Growth: PyTorch + scientific Python
conda create -y -n flg python=3.11 && conda activate flg && \
  pip install torch --index-url https://download.pytorch.org/whl/cu126 && \
  pip install numpy scipy pandas scikit-learn wfdb unrar-cffi && \
  python -c "import torch;print('flg torch',torch.__version__,torch.cuda.is_available())"
conda deactivate
# Subgoal: OGBench + JAX (reference HIQL in ogbench/impls)
conda create -y -n fst python=3.10 && conda activate fst && \
  pip install -r ~/next_work/subgoal_teaching/ext/ogbench/impls/requirements.txt && \
  python -c "import jax,ogbench,mujoco;print('fst jax',jax.__version__,jax.devices(),'mujoco',mujoco.__version__)"
echo SETUP_DONE
