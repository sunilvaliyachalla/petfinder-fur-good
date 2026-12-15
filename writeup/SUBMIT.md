# Submitting the Kaggle Writeup (owner's steps)

Deadline: 2027-02-28. Everything below is ready except the steps that need your accounts.

1. **Turn on GitHub Pages** (once): repository Settings > Pages > Deploy from a branch > `sponsor-a-paw`, folder
   `/docs`. The demo then opens at https://sunilvaliyachalla.github.io/petfinder-fur-good/.
2. **Make the notebook public**: https://www.kaggle.com/code/sunilkumarvachalla/sponsor-a-paw-predict-the-wait-fund-the-wait
   (Settings > Sharing > Public), after checking its latest version ran without errors.
3. **Record the video** with `writeup/VIDEO_SCRIPT.md` (under 3 minutes) and upload it to YouTube (public or
   unlisted).
4. **Create the Writeup** on the competition page: paste `writeup/WRITEUP.md` (1,165 words; the limit is 1,500), use
   `writeup/media/cover.png` as the cover image, add the screenshots from `writeup/media/` where they help
   (`hero.png`, `feed.png`, `sponsored.png`, `held.png`, `checker.png`, `facts.png`, `phone-feed.png`), and attach
   the video link, the public notebook and the repository link.
5. If the form asks for a track, choose the one that fits best; the strongest points are the RM 0 running cost per
   1,000 users and the donation guard.

If any number changes, rebuild instead of editing by hand: `python ml/train.py ...`, `python ml/guard.py`,
`python ml/cost_model.py`, the notebook (`notebook/build.py --execute`), then `python writeup/build.py`.
