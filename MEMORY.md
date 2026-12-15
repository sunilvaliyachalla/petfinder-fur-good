# Standing orders for this repository (Sponsor-a-Paw, PetFinder.my - AI Fur Good)

- Owner: sunilvaliyachalla. Explain things to the owner in simple Malayalam, briefly.
- Goal: a winning entry for the Kaggle hackathon "PetFinder.my - AI Fur Good" (deadline 2027-02-28 23:59 UTC).
  Deliverables: Kaggle Writeup (<= 1,500 words) with a cover image, screenshots and a YouTube demo video (<= 3 min);
  a public Kaggle Notebook that runs end to end; a live working fundraising system that judges can test on fresh
  inputs, kept online through judging; this public repo.
- Rubric: Data Science & Modeling 30, Impact & Viability 30, Functionality & UX 20, Operating Cost & Margin 10,
  Writeup & Video 10. Category awards: Budget Deployment, Community Engagement, Premium Feature ($5k each).
- Product: Sponsor-a-Paw. A model trained on the PetFinder.my Adoption Prediction data predicts how long each pet
  will wait; long-stayers get monthly micro-sponsorships sized to their expected care cost; rescuers get what-if
  tips that shorten the wait. Inference runs in the browser (static site in docs/ on GitHub Pages): about $0 per 1,000 users.
- Data rules: never scrape or call the live PetFinder.my site; never publish competition data rows, descriptions or
  photos on the public site (redistribution is not allowed) - the demo shows synthetic pets; only trained model
  parameters and aggregate statistics leave the notebook. Payments are simulated (sandbox), never real.
- Branch policy: work on the working branch; never push to the default branch; never force-push.
- Never invent results: every number in the README, the site or the Writeup comes from a run that is in the notebook.
- Gates before any push: `python -m unittest discover -s tests` passes (both models' JS parity included);
  `npx playwright test` passes on desktop and phone (a video per test; never commit videos).
- Donation guard (`ml/guard.py`, `docs/guard.js`): mirrors the site's free checks and features; change
  `ml/guard.py`, `docs/guard.js` and `docs/app.js` together, then re-run `python ml/guard.py`.
- Cloud sandbox setup: Python venv with pandas, scikit-learn, lightgbm; `npm install` (Playwright 1.63.0 uses the
  browsers in PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers); competition CSVs live outside the repo.
- After any change under docs/, run `python ml/cost_model.py` (a unit test fails if docs/data/costs.json is stale).
- GitHub Pages' terms exclude sites mainly for commercial transactions: keep the demo in test mode; a live version
  moves the static files to a host that allows payments.
- The writeup is generated: change `writeup/build.py`'s template, never `writeup/WRITEUP.md` by hand. Screenshots and
  the cover come from `node writeup/media.mjs` (run it after any visible site change).
- Kaggle notebook: https://www.kaggle.com/code/sunilkumarvachalla/sponsor-a-paw-predict-the-wait-fund-the-wait
  (private, id 152417513). Kaggle runs Python 3.13 with older libraries; never pip-install into the kernel
  (it broke numpy in version 1); the setup cell installs the pins into a separate folder for the scripts only.
- Last verified: 2026-12-15, phase 7: unit tests 8/8, model and guard parity OK, Playwright 14/14.
- Roadmap: plan/ROADMAP.md.
