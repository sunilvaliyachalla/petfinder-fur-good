# Sponsor-a-Paw: roadmap

Hackathon: PetFinder.my - AI Fur Good (Kaggle). Deadline 2027-02-28 23:59 UTC.

| Phase | What | Status |
|---|---|---|
| 0 | Owner: public repo created; old competitions' rules accepted | done |
| 1 | ML pipeline `ml/train.py`: listing-form features, LightGBM multiclass on AdoptionSpeed, GroupKFold by rescuer, baselines, calibration; export `docs/model/model.json` | done (long-stay AUC 0.77, QWK 0.39) |
| 2 | Browser model runtime `docs/model.js` (tree evaluator + softmax) with a parity test against Python | done (max diff < 2e-6) |
| 3 | Web app MVP: sponsor feed ranked by uncovered days, pet dialog with wait bands and care goal, test-mode checkout with safeguards, rescuer listing checker with what-if tips | done (first version) |
| 4 | Safeguards: rate limits, honeypot, anomaly scoring of donation events (synthetic logs) | done 2026-12-15: `ml/guard.py` + `docs/guard.js`; Isolation Forest holds 47% of simulated abuse at 0.8% ordinary false holds (rule baseline 60% at 5.6%); JS parity exact; unit tests 6/6, Playwright 14/14 (desktop + phone) |
| 5 | Kaggle Notebook (private first, public at submission) reproducing training, validation and error analysis | done 2026-12-15: `notebook/sponsor-a-paw.ipynb` (built by `notebook/build.py`); Kaggle versions 2 and 3 ran clean on Kaggle (Python 3.13): model file identical to the website's, every number matches, outputs hold only the public models and reports; private at https://www.kaggle.com/code/sunilkumarvachalla/sponsor-a-paw-predict-the-wait-fund-the-wait |
| 6 | GitHub Pages deployment (owner enables Pages once), cost model per 1,000 users | cost model done 2026-12-15 (`ml/cost_model.py` -> `docs/data/costs.json`, shown on the site; 128.6 KB per first visit, RM 0 per 1,000 users plus the payment fee); Pages: waiting for the owner to enable it (Settings > Pages > branch `sponsor-a-paw`, folder `/docs`) |
| 7 | Writeup draft (<= 1,500 words), screenshots, cover image, demo-video script | done 2026-12-15: `writeup/WRITEUP.md` (1,165 words, every number filled from a run by `writeup/build.py`), `writeup/media/` (7 screenshots + cover, made by `writeup/media.mjs`), `writeup/VIDEO_SCRIPT.md` (2:40), `writeup/SUBMIT.md` (owner's steps) |
| 8 | Owner: record the video, submit the Writeup | owner |

## Notes

- Phase 4 (2026-12-15, scheduled run under the owner's standing order): the guard's numbers come from simulated logs
  with attack patterns we wrote; the README and the site say so. Large first gifts are not caught and are left to the
  payment provider's card checks. A live deployment must run the guard server-side (phase 6 cost model).
- Phase 7 (2026-12-15): fixed the synthetic demo pets seen in the phase 4 videos: cat descriptions no longer use dog
  phrases, descriptions end on whole sentences, pets with covered days have at least one sponsor, and proper breed
  names keep their capitals.
