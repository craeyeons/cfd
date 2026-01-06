#!/bin/bash
#SBATCH --job-name=fenics
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=01:00:00

module load anaconda
conda activate fenics-dev

srun python main.py
