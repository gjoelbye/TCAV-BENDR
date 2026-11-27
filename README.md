# TCAV-BENDR

Code for the paper **"Concept-Based Explainability for an EEG Transformer Model"** (IEEE MLSP 2023).

Anders Gjølbye Madsen, William Theodor Lehn-Schiøler, Áshildur Jónsdóttir, Bergdís Arnardóttir, Lars Kai Hansen

[Paper on arXiv](https://arxiv.org/abs/2307.12745) · [Paper PDF](reports/Explainable_BENDR____MLSP_2023_Paper.pdf) · [Poster](reports/Poster_blue_2.pdf)

The project applies Testing with Concept Activation Vectors (TCAV) to BENDR, a transformer model for EEG, using concepts defined both from labelled EEG data and from anatomically localised source activity.

## Repository layout

| Path | Contents |
|---|---|
| `src/concept generation/` | Scripts that build anatomical concepts for the TUH EEG and MMIDB datasets |
| `src/source localization/` | Source-activity computation and the experiment runner |
| `src/visualization/` | Notebooks for the TCAV figures and concept illustrations |
| `data_process/` | Selection and preprocessing of TUH EEG recordings |
| `jobs/` | Cluster job script for the TUH pipeline |
| `notebooks/` | Pilots, sanity checks, concept-generation development and extra visualizations |
| `reports/` | The paper, the poster and the figures |

The BENDR model code and the TCAV implementation used in the experiments live in the companion fork [gjoelbye/BENDR](https://github.com/gjoelbye/BENDR).

## Setup

```bash
pip install -r requirements.txt
```

## Data

No datasets are distributed with this repository. The experiments use the [Temple University Hospital EEG Corpus](https://isip.piconepress.com/projects/tuh_eeg/) and the [EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/) (MMIDB), which must be obtained from their providers. Paths in the scripts point to the original cluster locations and need to be adapted.

## Citation

```bibtex
@inproceedings{madsen2023concept,
  title     = {Concept-Based Explainability for an {EEG} Transformer Model},
  author    = {Madsen, Anders Gj{\o}lbye and Lehn-Schi{\o}ler, William Theodor and J{\'o}nsd{\'o}ttir, {\'A}shildur and Arnard{\'o}ttir, Bergd{\'i}s and Hansen, Lars Kai},
  booktitle = {2023 IEEE 33rd International Workshop on Machine Learning for Signal Processing (MLSP)},
  year      = {2023},
  note      = {arXiv:2307.12745}
}
```
