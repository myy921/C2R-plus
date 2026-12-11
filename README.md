<h1 align="center">C<sup>2</sup>R++: From Example-level to Learner-Level Supervision<br>for Robust Dataset Distillation</h1>

<p align="center"><strong>Extended from C<sup>2</sup>R</a>, ICML 2026 Oral</strong></p>

<p align="center"><img src="docs/c2rpp-framework.png" width="90%" alt="C2R++ framework"></p>

<p align="center">
  <strong>Muquan Li</strong><sup>1</sup> · <strong>Yingyi Ma</strong><sup>1</sup> · <strong>Tao He</strong><sup>1,*</sup> ·
  <strong>Ming Li</strong><sup>2</sup> · <strong>Jingkuan Song</strong><sup>3</sup> · <strong>Haizhou Li</strong><sup>4</sup>
</p>

<p align="center">
  <sup>1</sup>University of Electronic Science and Technology of China<br>
  <sup>2</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)<br>
  <sup>3</sup>Tongji University · <sup>4</sup>The Chinese University of Hong Kong, Shenzhen<br>
  <sup>*</sup>Corresponding author
</p>

This is the official implementation of <strong>C<sup>2</sup>R++: From Example-level to Learner-Level Supervision for Robust Dataset Distillation</strong>. C<sup>2</sup>R++ extends the example-level supervision of C<sup>2</sup>R with learner-level relative risk matching and a student-adaptive curriculum.

## 🔭 Abstract

Robust dataset distillation seeks to synthesize a small training set from which a student can learn to classify both clean and adversarial examples. Our earlier C<sup>2</sup>R framework prioritizes vulnerable examples and separates competing classes during distillation. Yet a student and a robust reference model can have similar losses on synthetic images even when the student incurs a much higher loss on real images of the same class. As distillation proceeds, students trained on earlier images may no longer reflect what a fresh student learns from the current set.

We introduce C<sup>2</sup>R++, which addresses both problems through student feedback. First, relative risk matching compares the mean clean losses of a fixed robust reference and multiple students within each class. It uses the loss gaps on real images as targets for the synthetic images, penalizing the largest gap discrepancy along with the reference's synthetic loss. Second, a student-adaptive curriculum adds a student trained on the current images to the learner bank at each stage, so that both new and earlier students guide subsequent updates.

C<sup>2</sup>R++ improves mean adversarial accuracy over C<sup>2</sup>R on each of three low-resolution datasets and six higher-resolution ImageNet subsets. On the low-resolution datasets, it also leads at all five tested set sizes in mean AutoAttack accuracy across four perturbation radii.

## 📊 Main results

<p align="center">
  <img src="docs/table-1-low-resolution.png" width="100%" alt="Table I: clean and adversarial accuracy on CIFAR-10, CIFAR-100, and TinyImageNet">
</p>

Table I reports clean and adversarial accuracy on CIFAR-10, CIFAR-100, and TinyImageNet at a perturbation radius of $\epsilon=2/255$.

| CIFAR-100 | TinyImageNet |
|:---:|:---:|
| ![Distilled CIFAR-100 images](docs/gallery-cifar100.png) | ![Distilled TinyImageNet images](docs/gallery-tinyimagenet.png) |

The galleries show decoded synthetic images for 24 classes at IPC=50, following the manuscript setting in which the images are distilled with learner feedback alone.

## ⚙️ Installation

C<sup>2</sup>R++ requires Python 3.10 or later. First, install a PyTorch and torchvision build compatible with your CPU or CUDA environment by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

The commands below assume that `python` points to Python 3.10 or later. Use `python3` instead if your system does not provide a `python` command.

### Core installation

Install only the dependencies required for distillation, evaluation, and the CPU smoke test:

```bash
python -m pip install -e .
```

### Full reproduction environment

To run all benchmark attacks and generate the paper figures, install the optional benchmark and plotting dependencies together with the core package:

```bash
python -m pip install -e ".[benchmark,plots]"
```

The `benchmark` extra installs `torchattacks==3.5.1`, while the `plots` extra installs Matplotlib. Choose either the core installation or the full reproduction environment; the second command already includes the core package. Dataset files, checkpoints, and experiment outputs are intentionally kept outside version control.

<details>
<summary><strong>Repository structure</strong></summary>

```text
.
├── c2rpp/
│   ├── method.py                 # Example-level updates and the staged C2R++ loop
│   ├── bank.py                   # Learner bank, real targets, and RRM updates
│   ├── attacks.py                # Adversarial evaluation attacks
│   ├── evaluation.py             # Reference and student training/evaluation
│   ├── study.py                  # Paper experiment scheduler
│   ├── report.py                 # Metrics and image galleries
│   ├── diagnostics.py            # Held-out learner diagnostics
│   ├── figures.py                # Drop-rate, sensitivity, and efficiency figures
│   ├── analysis_figure.py        # Diagnostic analysis figures
│   └── presets/                  # Paper and smoke-test configurations
├── tests/                        # Objective, protocol, and reporting tests
└── pyproject.toml
```

</details>

## 🚀 Quick start

The offline CPU smoke study checks the complete training and evaluation pipeline on a deterministic two-class toy dataset. It trains a reference, distills a synthetic dataset, and evaluates two independently initialized students using a deliberately shortened schedule. It is intended as a functional check, not as a reproduction of the paper results.

```bash
python -m c2rpp.study smoke \
  --execute \
  --device cpu \
  --threads 2 \
  --runs runs/smoke-demo

python -m c2rpp.report metrics \
  runs/smoke-demo \
  --output runs/smoke-demo/metrics.csv
```

Commands produced by `c2rpp.study` are previews by default. Add `--execute` only when you are ready to run them.

## 🧪 Reproduction

### Dataset preparation

CIFAR-10 and CIFAR-100 can be downloaded through torchvision with `--download`. TinyImageNet, ImageNet-1K subsets, and ImageNette v2 must be prepared locally under `data/`. The loader accepts `tiny-imagenet-200/{train,val}`, `imagenet/{train,val}`, and `imagenette2/{train,val}` directory layouts with class-specific subdirectories.

### Dataset distillation

The following command reproduces one CIFAR-100, IPC=30 setting from Tables I and II. Omit `--seed 0` to schedule all five paired runs.

```bash
python -m c2rpp.study lowres \
  --dataset cifar100 \
  --ipc 30 \
  --seed 0 \
  --data-root data \
  --download \
  --device cuda \
  --execute
```

### Evaluation and reporting

```bash
python -m c2rpp.report metrics runs --output runs/metrics.csv
```

Additional suites are available through `python -m c2rpp.study --help`, including the main comparisons, stronger attacks, component and reference ablations, sensitivity analysis, cross-architecture generalization, transfer evaluation, image galleries, learner diagnostics, and equal-time comparisons.

## ✅ Tests

Run the regression suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover the streamed RRM derivative, paired experiment controls, attack reuse, decoding, dataset fingerprints, evaluation state, reporting, and figure generation.

## 📝 Citation

If you find C<sup>2</sup>R++ or this code useful in your research, please cite our work. The BibTeX entry will be added upon publication.

```bibtex
coming soon...
```

## 🙏 Acknowledgements

The adaptive dataset-level attack in `c2rpp/adaptive_evaluation.py` is adapted from [Adaptive Auto Attack](https://github.com/liuye6666/adaptive_auto_attack) and retains its upstream MIT notice. The evaluation suite also interfaces with `torchattacks` and follows the dataset and attack protocols described in the papers.
