# SNN-Drone: Quick Start

Implementation of **[SNN-Drone: Low-Power Drone-View Object Detection With Integer-Valued Spiking Neural Networks](https://doi.org/10.1109/JIOT.2025.3644346)**, IEEE Internet of Things Journal, 2026.

The research code is uploaded unchanged. This guide describes the original scripts and their local path requirements.

## Install

Use a Linux environment with a CUDA GPU. `environment.yaml` contains the original environment snapshot (Python 3.9 / PyTorch 2.0.0).

```bash
git clone https://github.com/iliaohai/SNN-Drone.git
cd SNN-Drone
conda env create -f environment.yaml
conda activate lxh_yolo
pip install -r requirements.txt
pip install spikingjelly==0.0.0.0.14
pip install -e . --no-deps
```

The SNN modules also import `timm`, `einops`, and `torchinfo`, which are listed in the environment snapshot. Use this repository's bundled `ultralytics` fork. The original code constructs the model on CUDA.

## UAVDT-SNN

Download all archives and `SHA256SUMS` from the [UAVDT-SNN release](https://github.com/iliaohai/SNN-Drone/releases/tag/uavdt-snn-v1). Put them in `downloads/` and run from the repository root:

```bash
(cd downloads && sha256sum -c SHA256SUMS)
for part in downloads/UAVDT-SNN-part-*.tar.gz; do tar -xzf "$part"; done
```

Every part is an independent archive; extract all parts. Images and labels are restored under `datasets/UAVDT-SNN/{images,labels}/{train2017,val2017}/`. Labels use normalized YOLO boxes: `class x_center y_center width height`; classes are `0: Car`, `1: Truck`, `2: Bus`. `manifest.json` records file counts and checksums.

These are frame-difference event representations derived from UAVDT optical frames. `uavdt2snn.py` contains the conversion example (`T=4`, `threshold=4`). Original UAVDT terms apply to the derived imagery.

## Run the original scripts

Before running, configure the paths in your local copy:

1. In `data.yaml`, select the UAVDT-SNN block (the supplied active block is DIOR). Set `path` to the absolute path of `datasets/UAVDT-SNN`, use `images/train2017` and `images/val2017`, and set three classes: `Car`, `Truck`, `Bus`. For `test.py`, use an available held-out split and set its `split` argument accordingly.
2. `train.py` loads `pre-models/69M_best.pt` and builds `snn_yolov8l.yaml`. Supply your checkpoint at that path or adjust the initialization locally. It uses 2,000 epochs, batch size 8, and 640-pixel input.
3. `test.py` points to a DIOR checkpoint; set it to your trained checkpoint and matching dataset. `detect.py` contains placeholder image/checkpoint/output paths; set them before inference.

```bash
python train.py
python test.py
python detect.py
```

Other datasets, weights, training outputs, and logs are excluded; their directory structure is retained using `.gitkeep`. No pretrained weights are supplied. The original source README is preserved in README.upstream.md.

## Citation

```bibtex
@article{liao2026snndrone,
  author = {Liao, Hai and Chen, Song and Liang, Yan and Min, Fan},
  title = {SNN-Drone: Low-Power Drone-View Object Detection With Integer-Valued Spiking Neural Networks},
  journal = {IEEE Internet of Things Journal},
  year = {2026},
  volume = {13},
  number = {5},
  pages = {9375--9395},
  doi = {10.1109/JIOT.2025.3644346}
}
```

Built on [Ultralytics](https://github.com/ultralytics/ultralytics), [SpikeYOLO](https://github.com/BICLab/SpikeYOLO), and [SpikingJelly](https://github.com/fangwei123456/spikingjelly). See [LICENSE](LICENSE) and upstream notices.
