# GeoPredict

Predicts rock facies from wireline logs, and is tested on wells it has never seen.

A geologist normally assigns facies by describing core, which exists for few wells. GeoPredict
learns from nine cored wells in the Council Grove gas reservoir (Kansas) and labels every half foot
of a new well from its logs, with a confidence for each label.

![Core description and prediction for the two blind wells](reports/figures/blind_wells.png)

## Results

Every score below is on wells the model never saw. Two tests are used: leaving out each of the nine
training wells in turn, and STUART and CRAWFORD, the blind wells of the
[SEG 2016 machine learning contest](https://github.com/seg/2016-ml-contest).

| Model | Nine wells, one left out | Two blind wells |
|---|---:|---:|
| Always the most common facies | 23.1% | 13.7% |
| Most common facies for the marine flag | 39.5% | 29.4% |
| Version 1 (random forest) | 51.0% | 55.7% |
| **Version 3** | **57.3%** | **58.1%** |
| Version 1, logs only | not run | 28.7% |
| **Version 3, logs only** | **53.5%** | **52.7%** |

- **Is it better than version 1?** On the nine wells, yes: 8 of 9 improve, by 6.1 points on average
  (Wilcoxon p = 0.008). On the two blind wells the gain is 2.3 points with a 95% interval of -2.5 to
  +7.7, too small a test to settle it. Blind macro F1 is no better (0.42 against 0.44).
- **Uncertainty.** The 95% interval on the blind 58.1% is 51% to 65% (bootstrap over 10 ft blocks).
- **Confidence.** The most confident half of the blind predictions is right 71% of the time. The
  calibration error is 0.11 in STUART and 0.07 in CRAWFORD.
- **Do the parts earn their place?** The ensemble beats each tree model. Its lead over the CNN alone
  is 0.4 points, and the HMM adds nothing measurable. Both are within noise.

### Two leaks found and removed

1. **Random rows.** Version 1 reported about 70%. Samples are half a foot apart and beds are several
   feet thick, so a random split trains on the neighbours of every test sample. On whole unseen
   wells the same model scores 51%.
2. **A pseudo-well in the contest data.** All 80 rows of `Recruit F9` are copies of bafflestone
   samples from real wells, 6 of them from the blind well STUART. Version 2 trained on them, so its
   published scores (57.7% and 60.2%) did not come from fully unseen wells. Version 3 drops the
   pseudo-well, and a test fails if any training row appears in a test well.

The blind score fell from 60.2% to 58.1%. Removing the copies accounts for about 0.6 points. The rest
comes from giving the CNN more weight, which scored better on the nine training wells and worse on
the two blind ones. Undoing it after seeing the blind score would be tuning to the test, so it
stays. The blind wells have now been scored twice and are no longer a fresh test.

### What would make it more accurate

![Accuracy on unseen wells against number of training wells](reports/figures/learning_curve.png)

More cored wells. Accuracy is still rising at eight training wells. Design changes are not the
limit: ten CNN variants, a pretrained tabular model (TabICL, tried on raw logs only) and priors from
formation tops gave no reliable gain over this model on the nine training wells.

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

![The dashboard on blind well STUART](reports/figures/dashboard.png)

## It can learn from new wells

`scripts/add_wells.py` takes newly cored wells and replaces the deployed model only if that is safe:

```
new wells → check columns, sampling, labels, copied rows → score the current model on them
          → retrain with them → compare both models on the same held-out wells → promote or keep
```

The new model must not lose accuracy on average, and no single well may drop by more than 5 points.
Adding STUART and CRAWFORD passed: +0.6 points for the full model and +0.4 for logs only, which is
within noise. Uploaded wells use that model. The blind wells in the dashboard always use the
original one, which never saw them.

Each model has a JSON card with its training wells, library versions and checksum.

## What changed from version 1

| Version 1 | Now |
|---|---|
| Scored on random rows | Scored on unseen wells, with trivial baselines |
| Trained on copies of test rows | Copies removed and tested for |
| Filled in missing geology curves with constants | Separate model trained without them |
| Fed density porosity in as neutron-density separation | Computes the separation from both logs |
| Left resistivity unlogged when its median was 5 ohm-m or less | Converts resistivity to log10 always |
| Mixed fractional and percent porosity | Converts by magnitude, even if the label is wrong |
| Predicted facies for wells with only a gamma ray log | Explains what is missing and stops |
| Assumed feet and 0.5 ft sampling | Converts depth units and resamples to 0.5 ft |
| No way to add wells | Checked, gated retraining |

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
python scripts/evaluate.py --blind   # the scores in the tables
python scripts/train.py              # the models in models/
python scripts/learning_curve.py     # accuracy against number of wells
python scripts/add_wells.py --blind  # the retraining demonstration
python scripts/figures.py
pytest
```

The contest data are downloaded from the SEG repository on first use. They are not included here
because they were not released under an open licence.

## Limits

- Trained on one formation in one area. Predictions elsewhere are not validated. The dashboard
  flags samples and whole curves that look unlike the training wells, but that cannot confirm the
  formation.
- Some facies are missed almost entirely. In the blind wells it finds none of the 55 mudstone, 14
  nonmarine sandstone or 6 bafflestone samples. Version 1 found 11 of the mudstone samples.
- "Within adjacent facies" scores (90% here) sound high, but the marine flag alone gives 77%, so
  they are not used as a headline.
- Nine blind samples are marine sandstone, which is not a training class. They count as errors.
- The full model needs `NM_M` and `RELPOS`, which a geologist has to supply.

### Why mudstone is missed

Mudstone and wackestone look alike on these logs, and what separates them changes from well to
well. A model trained only to split the two scores an AUC of 0.91 on random rows. Within single
unseen wells it averages 0.61, from 0.42 to 0.77, where 0.5 is a coin flip. So there is some signal,
but not a dependable one. Favouring mudstone in the full model does not help: at four times the
weight it finds 18% of the mudstone, only 14% of its mudstone calls are right, and accuracy drops
from 57.3% to 54.3%. The dashboard therefore says to read "wackestone" as "wackestone or mudstone".
`python scripts/mudstone_check.py` reproduces this from the training wells alone.

## Layout

```
app.py               Streamlit dashboard
geopredict/          LAS reader, features, models, decoding, metrics, retraining gate
scripts/             evaluate, train, add wells, learning curve, figures, mudstone check
models/              benchmark models, and production/ with the retrained ones
reports/             metrics, predictions, figures
tests/
```

## Credits

Data: Kansas Geological Survey and the University of Kansas, through the SEG 2016 contest. The
facies scheme follows Hall, B. (2016), *Facies classification using machine learning*, The Leading
Edge 35(10).
