# Sponsor-a-Paw

**Rescue pets that wait longest cost the most to care for. Sponsor-a-Paw estimates how long each pet will wait
and lets sponsors cover those days.** Built for the Kaggle hackathon
[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).

- **For sponsors:** a feed ranked by the days a pet still needs covered. Each pet shows its expected wait as a strip
  of day squares; sponsoring a week or a month fills them in. Payments are simulated (test mode).
- **For rescuers:** a listing checker. Fill in the listing as you would on PetFinder.my and see the expected wait,
  the care goal, and which changes (more photos, a fuller description, vaccination) would shorten the wait.
- **For the shelter's budget:** the model runs in the visitor's browser from a 243 KB file on a static site,
  so serving predictions costs nothing per user.

## The model

A LightGBM multiclass model predicts PetFinder.my's `AdoptionSpeed` band (same day, 1-7 days, 8-30 days,
31-90 days, over 100 days) from fields any rescuer types into a listing, trained on the 14,993 listings of
the [PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) data.
Expected wait = sum over bands of probability x band days (the open "over 100 days" band counts as 120 days, an
assumption the site states).

Validation: 5-fold GroupKFold by RescuerID (out-of-fold), so no rescuer's listings are in both training and testing.

| | This model | Class prior | Age + photos only |
|---|---:|---:|---:|
| Log loss (lower is better) | 1.3436 | 1.4673 | 1.4313 |
| Spots 100+ day waits (AUC) | 0.7691 | 0.50 | 0.6657 |
| Wait-band agreement (QWK) | 0.3887 | n/a | 0.2026 |
| Mean error in expected days | 36.38 | 40.99 | n/a |

Calibration of "waits past 100 days": in the most confident tenth of listings the model says 64%
and 66% actually waited that long; in the least confident tenth, 5% vs
4%. Full numbers: [`ml/report.json`](ml/report.json).

## Run it

```bash
python ml/train.py --data /path/to/train.csv          # writes docs/model/model.json and ml/report.json
python ml/make_demo_pets.py                            # writes the synthetic demo pets
python -m http.server -d docs 8080                     # open http://localhost:8080
python -m unittest discover -s tests                   # pipeline + browser-model parity (needs node)
```

The website is `docs/` (served by GitHub Pages). No build step, no server.

## Data rules we follow

- The public site shows **synthetic** pets only; no competition rows, descriptions or photos are published. Only
  trained model parameters and aggregate validation numbers leave the notebook.
- The site never contacts the live PetFinder.my website or app.
- Payments are simulated.

## Status

Prototype in progress; see [`plan/ROADMAP.md`](plan/ROADMAP.md).

License: Apache-2.0.
