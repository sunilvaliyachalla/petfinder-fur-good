# Sponsor-a-Paw: roadmap

Hackathon: PetFinder.my - AI Fur Good (Kaggle). Deadline 2027-02-28 23:59 UTC.

| Phase | What | Status |
|---|---|---|
| 0 | Owner: public repo created; old competitions' rules accepted | done |
| 1 | ML pipeline `ml/train.py`: listing-form features, LightGBM multiclass on AdoptionSpeed, GroupKFold by rescuer, baselines, calibration; export `docs/model/model.json` | done (long-stay AUC 0.77, QWK 0.39) |
| 2 | Browser model runtime `docs/model.js` (tree evaluator + softmax) with a parity test against Python | done (max diff < 2e-6) |
| 3 | Web app MVP: sponsor feed ranked by uncovered days, pet dialog with wait bands and care goal, test-mode checkout with safeguards, rescuer listing checker with what-if tips | done (first version) |
| 4 | Safeguards: rate limits, honeypot, anomaly scoring of donation events (synthetic logs) | pending |
| 5 | Kaggle Notebook (private first, public at submission) reproducing training, validation and error analysis | pending |
| 6 | GitHub Pages deployment (owner enables Pages once), cost model per 1,000 users | pending |
| 7 | Writeup draft (<= 1,500 words), screenshots, cover image, demo-video script | pending |
| 8 | Owner: record the video, submit the Writeup | owner |
