# Conformer-ASR

##How to run (Made by Noah):

Note: 

Using the docker image will make it run utilizing only the RAM and CPU no GPU unfortunately

I ran this on bare metal linux since this is what I write most of my
applications in docker is not available on Windows. Cuda is not compatible on Docker 
for windows. If you have bare metal linux I would recommend running the Docker image
using podman instead of menually setting up everything since performance would be uneffected.
And it would be garuanteed to work out of the box.

Run any command you see here in the directory of this README file.

Command I uesd to run on Linux (might be different for windows) no docker:

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/train.py --config-dir configs 2>&1 | tee training_log.txt


Test Command Used for Podman image before running with actual data:
podman run --rm --gpus all conformer-asr --dummy

Command used for Docker with Podman (put the whole thing control C right click paste into the terminal with your folder directory):

//Replace with your actual paths:
podman run --rm \
  -v /home/why/Desktop/Speech-Recognition-Using-Conformer/data/raw:/app/data/raw:ro \
  -v ./outputs:/app/outputs \
  conformer-asr




## Ownership

| Owner     | Package                         | Other files                                                                                                                            |
| --------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Student 1 | `src/conformer_asr/data/`       | `configs/data.yaml`, `notebooks/data_exploration.ipynb`, `tests/test_data.py`                                                          |
| Student 2 | `src/conformer_asr/models/`     | `configs/model.yaml`, `tests/test_model.py`                                                                                            |
| Student 3 | `src/conformer_asr/training/`   | `configs/training.yaml`, `scripts/train.py`, `tests/test_training.py`, dependency changes                                              |
| Student 4 | `src/conformer_asr/evaluation/` | `configs/evaluation.yaml`, `scripts/evaluate.py`, `scripts/predict.py`, `notebooks/results_analysis.ipynb`, `tests/test_evaluation.py` |

References: [Conformer (2020)](https://arxiv.org/abs/2005.08100),
[LibriSpeech](https://www.openslr.org/12),
[RNN-Transducer](https://arxiv.org/abs/1211.3711).
