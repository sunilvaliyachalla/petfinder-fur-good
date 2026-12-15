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

## The donation guard

Free checks run first: a hidden honeypot field, at least 2.5 seconds to fill the form, at most 5 sponsorships
per browser in 10 minutes, RM 5 to RM 2,000 a gift, and a valid receipt email. A second model then scores every
sponsorship that passes them against the same browser's recent tries (amount, time to fill the form, gap since the
last try, how many sponsorships, receipt emails, pets and repeated amounts, blocked tries) and **holds unusual ones
for a volunteer to review** before they count, with the reasons in plain words.

There is no real donation log, so [`ml/guard.py`](ml/guard.py) simulates 30 days: 20,000 ordinary sponsor
browsers (single gifts, people who sponsor several pets in one sitting, typos, autofill) plus five abuse patterns we
wrote ourselves (stolen-card testing, scripted bursts, one browser cycling receipt emails, big first gifts, and
blocked tries followed by successes). An Isolation Forest is fitted **without labels** on days 0-19, the hold
threshold is set on days 20-24 so that at most 1% of ordinary sponsors are held, and days 25-29 are the test.

| Test window (5,175 sponsorships, 220 of them abuse) | Isolation Forest | Hand-written velocity rule |
|---|---:|---:|
| Abuse held for review | 47% | 60% |
| ... not counting each browser's first try | 60% | 77% |
| Ordinary sponsors held by mistake | 0.8% | 5.6% |
| Held sponsorships that were abuse | 73% | 33% |
| Abuse held when both may hold about 5% of ordinary sponsors | 68% | 60% |

The free checks alone block 38% of card-testing tries, 50% of scripted bursts and 69% of the blocked-then-success
pattern before scoring (and 3.8% of ordinary tries, mostly email typos that are then fixed). Large first gifts are
not caught (0%): they look like generous sponsors, so the site relies on the payment provider's card checks for
them. **These numbers show that the guard catches the patterns we simulated; they are not a measurement of real
fraud.** In the demo the guard runs in the browser; a live deployment runs the same model where payments are
confirmed, so a script cannot skip it. Full numbers: [`ml/guard_report.json`](ml/guard_report.json).

## What it costs to run

[`ml/cost_model.py`](ml/cost_model.py) measures every file a first visit downloads and how long the browser
models take, reads prices from the providers' pages (listed in the file with the date), and writes
[`docs/data/costs.json`](docs/data/costs.json), which the site's cost table shows. A unit test fails if a site file
changes without re-running it.

- **Hosting:** a first visit downloads 128.6 KB compressed, so 1,000 visitors use
  131.7 MB of GitHub Pages' 100 GB monthly allowance: RM 0.
- **Predictions and the donation guard:** run in the browser: RM 0 per 1,000 users. A live site would run the guard
  where payments are confirmed, in a Cloudflare Worker whose free plan allows 100,000 requests a day.
- **Payments:** only the provider's fee. On a RM 70 gift that is RM 1.66 by FPX (HitPay) to
  RM 3.10 by card (Stripe), so 95.6% to 97.6% reaches the shelter.
- GitHub Pages hosts this **test-mode** demo. Its terms exclude sites mainly for commercial transactions, so a live
  version would serve the same static files from a host that allows payments, such as Cloudflare Pages.

## The notebook

[`notebook/sponsor-a-paw.ipynb`](notebook/sponsor-a-paw.ipynb) (also on Kaggle, private until submission) runs
`ml/train.py` and `ml/guard.py` at a pinned commit, checks that the model file it builds is byte-identical to the one
the website loads, and adds calibration, how much of the long-wait population the ranked feed reaches first, error
analysis by segment, the rescuer what-if effects, care goals and the guard results. Rebuild it with
`SPA_REPO=. PF_DATA=/path/to/train.csv python notebook/build.py --execute`.

## Run it

```bash
python ml/train.py --data /path/to/train.csv          # writes docs/model/model.json and ml/report.json
python ml/make_demo_pets.py                            # writes the synthetic demo pets
python -m http.server -d docs 8080                     # open http://localhost:8080
python ml/guard.py                                     # writes docs/model/guard.json and ml/guard_report.json
python ml/cost_model.py                                # writes docs/data/costs.json (after any site change)
python -m unittest discover -s tests                   # pipelines + browser parity for both models (needs node)
npm install && npx playwright test                     # end-to-end, desktop and phone, a video per test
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
