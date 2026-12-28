# GeoPredict

Predicts rock facies from wireline logs, and is tested on wells it has never seen.

A geologist normally assigns facies by describing core, which exists for few wells. GeoPredict
learns from nine cored wells and one pseudo-well in the Council Grove gas reservoir (Kansas) and
labels every half foot of a new well from its logs, with a confidence for each label.

![Core description and prediction for the two blind wells](reports/figures/blind_wells.png)

## Results

The test is the one used by the [SEG 2016 machine learning contest](https://github.com/seg/2016-ml-contest):
STUART and CRAWFORD, two wells kept out of training entirely.

| Model | Test | Accuracy | Macro F1 | Within adjacent facies |
|---|---|---:|---:|---:|
| Version 1 (random forest) | Random rows, inflated by leakage | 69.5% | 0.68 | 94.4% |
| Version 1 | Leave one well out | 51.8% | 0.43 | 91.0% |
| Version 1 | Blind wells | 55.0% | 0.45 | 87.1% |
| **Version 2** | Leave one well out | **57.7%** | **0.49** | **92.0%** |
| **Version 2** | Blind wells | **60.2%** | 0.43 | **91.1%** |
| Version 1, no geology curves | Blind wells | 27.9% | 0.17 | 45.7% |
| **Version 2, logs only** | Blind wells | **54.5%** | **0.39** | **85.7%** |

- **Why 69.5% was not real.** Samples are half a foot apart and beds are several feet thick. A
  random split puts the neighbours of each test sample in the training set, so the model is graded
  on rock it has already seen. Holding out whole wells removes that.
- **How it compares.** The contest was won with a median score of 0.639. Rerunning the winning
  method with this repository's scoring gives about 0.624. Version 2 scores 0.602, below the winner.
- **Uncertainty.** The 95% interval on the 60.2% is 54% to 66% (bootstrap over 10 ft blocks).
  Two wells are a small test.
- **Confidence means something.** The most confident half of the blind predictions is right 71% of
  the time, and the calibration error is 0.04.
- **"Adjacent"** counts a prediction as right if it is a facies that grades into the true one, as
  the contest defined it.

The model design was fixed using leave-one-well-out scores on the training wells, and committed
before the blind wells were scored.

## How it works

```
LAS file → units, mnemonics, 0.5 ft sampling → features → ExtraTrees ┐
                                                          XGBoost    ├→ average → HMM → calibrated
                                                          1D-CNN     ┘                  probabilities
```

- **LAS reader.** Matches vendor mnemonics, converts porosity and resistivity to the training
  units, drops impossible readings, and refuses wells without the required logs.
- **Features.** Each curve with its neighbours and gradient, neutron and density separated, and
  position inside the current marine or nonmarine interval. Missing PE is regressed from the other
  curves.
- **1D-CNN.** Dilated convolutions see about 15 ft of rock. Training randomly shifts and rescales
  the logs to imitate calibration differences between wells. It trains in PyTorch and runs in plain
  NumPy, so the dashboard needs no deep learning framework.
- **Hidden Markov model.** Uses how often each facies follows another to clean up isolated samples.
- **Two variants.** The full model needs the geologist's marine indicator (`NM_M`) and relative
  position (`RELPOS`). Most LAS files lack them, so a second model uses the logs alone.

## What changed from version 1

| Version 1 | Version 2 |
|---|---|
| Scored on random rows | Scored on unseen wells |
| Filled in missing geology curves with constants | Separate model trained without them |
| Fed density porosity in as neutron-density separation | Computes the separation from both logs |
| Left resistivity unlogged when its median was 5 ohm-m or less | Converts resistivity to log10 always |
| Mixed fractional and percent porosity | Converts to percent |
| Predicted facies for wells with only a gamma ray log | Explains what is missing and stops |
| Rolling features assumed 0.5 ft sampling | Resamples every file to 0.5 ft |

The original notebook is kept in [`notebooks/version_1_training.ipynb`](notebooks/version_1_training.ipynb).

## Run it

Python 3.12:

```bash
git clone https://github.com/divi1707/Geopredict.git
cd Geopredict
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens on a blind well beside its core description. `sample data/` has LAS files to
upload, including one with only a gamma ray log that should be refused.

To retrain and check:

```bash
pip install -r requirements-dev.txt
python scripts/evaluate.py --blind   # every number above
python scripts/train.py              # the models in models/
python scripts/figures.py
pytest
```

The contest data are downloaded from the SEG repository on first use. They are not included here
because they were not released under an open licence.

## Limits

- Trained on one formation in one area. Predictions elsewhere are not validated. The dashboard
  flags logs that look unlike the training wells, but that check cannot confirm the formation.
- Some facies are missed almost entirely. In the blind wells it finds none of the 55 mudstone, 14
  nonmarine sandstone or 6 bafflestone samples. Mudstone mostly comes out as wackestone, which it
  grades into. Version 1 found 20% of the mudstone, so this is a step back, and it is why blind
  macro F1 is no better than version 1's.
- Nine blind samples are marine sandstone, which is not a training class. They count as errors.
- Fine and coarse siltstone are often confused with each other.

### Why mudstone is missed

Mudstone and wackestone look alike on these logs, and what separates them changes from well to
well. A model trained only to split the two scores an AUC of 0.91 on random rows but 0.53 on unseen
wells, where 0.5 is a coin flip. Favouring mudstone in the full model does not help: at four times
the weight it finds 13% of the mudstone, only 11% of its mudstone calls are right, and accuracy
drops from 57.7% to 54.6%. The model was therefore left alone, and the dashboard says to read
"wackestone" as "wackestone or mudstone". With the two merged, accuracy on unseen training wells is
62.3%. `python scripts/mudstone_check.py` reproduces this from the training wells alone.

## Layout

```
app.py               Streamlit dashboard
geopredict/          LAS reader, features, models, decoding, metrics
scripts/             evaluate, train, figures, mudstone check
models/              trained models
reports/             metrics, predictions, figures
tests/
```

## Credits

Data: Kansas Geological Survey and the University of Kansas, through the SEG 2016 contest. The
facies scheme follows Hall, B. (2016), *Facies classification using machine learning*, The Leading
Edge 35(10).
