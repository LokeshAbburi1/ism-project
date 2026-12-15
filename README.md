# Missing momentum with a sloped BDT, CNN, and GNN

This project reconstructs missing transverse momentum (MET) in real CMS open data (Run2016H, Z to two muons with the muons hidden, so the true answer can be known).
The model combines a CNN, a GNN, and boosted decision trees that have a slope, so all three train together in conjunction.

`run_model.py` runs the already trained model. The trained weights and test collisions are in `weights.bin`, so training is not needed.

`training_code/` has the scripts that were used to download the data, train, and test.

## Run it

Needs Python 3 with numpy, torch, and matplotlib:

```
pip install numpy torch matplotlib
python run_model.py
```

To look at a different collision you can add its number. For example `python run_model.py 100`.

## Main results (6,275 real collisions)

| Method | RMS error in MET (GeV) |
|---|---|
| PF MET (CMS standard) | 37.05 |
| PUPPI MET (CMS standard) | 35.54 |
| Ordinary BDT | 28.31 |
| This model | 27.75 |

The error was 25% lower than PF MET.
