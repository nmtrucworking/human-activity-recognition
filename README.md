# Human Activity Recognition Using Smartphones

This project explores human activity recognition from smartphone sensor data. The
dataset contains measurements from the accelerometer and gyroscope of a Samsung
Galaxy S II worn by 30 volunteers while performing six activities:

- WALKING
- WALKING_UPSTAIRS
- WALKING_DOWNSTAIRS
- SITTING
- STANDING
- LAYING

The supplied data is already split into training and test sets and includes 561
engineered time- and frequency-domain features for each observation.

## Project structure

```text
.
├── data/
│   ├── activity_labels.txt
│   ├── features.txt
│   ├── train/
│   └── test/
├── test.ipynb
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
python -m pip install -r requirements.txt
```

## Getting started

Open [test.ipynb](test.ipynb) in Jupyter and use the files in `data/train` and
`data/test` for exploratory data analysis, preprocessing, model training, and
evaluation.

The feature and activity metadata are documented in:

- `data/features.txt`
- `data/features_info.txt`
- `data/activity_labels.txt`

## Dataset

This project uses the **Human Activity Recognition Using Smartphones Dataset**
by Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge L.
Reyes-Ortiz. The original dataset documentation and usage conditions are in
`data/README.txt`. If this dataset is used in publications, cite:

> Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L.
> Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using
> Smartphones*. ESANN 2013.

The dataset is distributed as-is. See `data/README.txt` for the full license and
attribution requirements.
