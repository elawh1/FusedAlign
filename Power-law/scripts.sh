#!/bin/bash
#SBATCH --job-name=script_dec16
#SBATCH --output=outputs/script_dec16.out
#SBATCH --error=errors/script_dec16.err
#SBATCH --mem=360GB
#SBATCH --time=00:60:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48

module load GCC/13.2.0 OpenMPI/4.1.6 networkx/3.2.1

python gen.py 10000 10 Power-law-Datasets/g10k 10000
python gen.py 20000 10 Power-law-Datasets/g20k 20000
python gen.py 50000 10 Power-law-Datasets/g50k 50000