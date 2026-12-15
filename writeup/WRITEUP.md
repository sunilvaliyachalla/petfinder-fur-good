# Sponsor-a-Paw: predict the wait, fund the wait

**Live demo:** https://sunilvaliyachalla.github.io/petfinder-fur-good/ · **Notebook:** https://www.kaggle.com/code/sunilkumarvachalla/sponsor-a-paw-predict-the-wait-fund-the-wait · **Code:** https://github.com/sunilvaliyachalla/petfinder-fur-good

## The problem

Every day a rescue pet waits for a home costs its rescuer food and vet care. The cost is not shared evenly: in
PetFinder.my's adoption records (14,993 listings from 5,595 rescuers), 28.0% of pets were still waiting
after 100 days. Those long-stayers cost their rescuers the most, day after day.

Sponsor-a-Paw turns a wait-time prediction into a funding plan. A model estimates how long each listed pet will
wait; the expected days times a daily care cost (RM 10 for a dog, RM 6 for a cat, set by the shelter) become the
pet's care goal; sponsors cover days; and rescuers get tips that shorten the wait itself.

## What you can do on the site

- **Sponsor the pets who will wait longest.** The feed is ranked by days still uncovered. Each pet shows its
  expected wait as a strip of day squares; sponsoring a week or a month fills them in, and the strip marks the
  days past 100. Payments run in test mode.
- **Check a listing before posting it.** A rescuer fills in the same fields as on PetFinder.my and sees the
  expected wait, the chance of each wait band, the care goal and the changes that would shorten the wait, such as
  more photos or a fuller description, each with the days it saves. Nothing typed leaves the device.
- **Trust the checkout.** Free checks stop bots, and a second model holds unusual sponsorships for review, with the
  reasons in plain words.

The demo shows made-up pets only: no competition rows, descriptions or photos are published.

## Data science

**Model.** LightGBM, five-class, on PetFinder.my's `AdoptionSpeed`, using only fields a rescuer types into a
listing form plus the rescuer's number of listings. That choice is deliberate: the site must score a brand-new pet
in the visitor's browser for free, so no photo pixels or text embeddings. The expected wait is the
probability-weighted sum of band days, counting "over 100 days" as 120 (a stated floor).

**Validation.** Five folds grouped by rescuer, out of fold. Rescuers list similar pets in a recognisable style, so
a random split would leak.

| | Model | Class prior | Age + photos only |
|---|---:|---:|---:|
| Log loss | 1.344 | 1.467 | 1.431 |
| Finds 100+ day waits (AUC) | 0.77 | 0.50 | 0.67 |
| Wait-band agreement (QWK) | 0.39 | n/a | 0.20 |
| Mean error, expected days | 36 | 41 | n/a |

**Calibration and ranking.** In the tenth of listings the model rates riskiest it predicts 64% will wait
100+ days, and 66% did; in the safest tenth, 5% predicted against 4% observed. Sponsoring the 20%
of listings the model ranks riskiest reaches 41% of all pets that waited 100+ days, against 20% for a random
order. That is the number that matters for the feed.

**Where it is wrong.** The weakest segment is age: 4-12 months (AUC 0.71). False alarms (high predicted risk,
adopted within a week) come mostly from single-listing rescuers: 55.7% of them, against 25.2% of
all listings. We cannot tell why from these fields; one guess is that private rescuers also rehome through
friends, which no listing records.

**Rescuer tips, honestly.** The same what-if the site runs, applied to every listing: waiving the fee is worth
4.0 days sooner on average where it applies, a 60-word description 3.2 days, five photos
2.8 days. Vaccination shows -1.3 days, because vaccinated pets are older (median 7 months
against 2), and age dominates. The site therefore shows a tip only where the model predicts a gain for
that pet, and calls tips estimates, not promises.

**Care goals.** Median goals are RM 496 for a dog and RM 279 for a cat. The riskiest fifth of
listings need 32% of all care money, which is why ranking matters.

## The donation guard

Fundraising sites attract stolen-card testing, scripts and people posing as many sponsors. The checkout first runs
free checks (a hidden honeypot field, at least 2.5 seconds to fill the form, five sponsorships per browser in ten
minutes, RM 5 to RM 2,000). An Isolation Forest then scores each sponsorship that passes against the same browser's
recent tries: amount, fill time, gap, number of sponsorships, receipt emails, pets, repeated amounts, blocked tries.

There is no real donation log to learn from, so we simulated 30 days (31,483 scored sponsorships) with five
abuse patterns we wrote ourselves, fitted the forest without labels on days 0-19, set the threshold on days 20-24
and tested on days 25-29. The forest held 47% of abuse tries (60% after a browser's first try) while
holding 0.8% of ordinary sponsors; 73% of held sponsorships were abuse. A hand-written velocity rule held
60%, but also 5.6% of ordinary sponsors (33% of its holds were abuse). Allowed the rule's
false-hold rate, the forest holds 68%. Large first gifts look like generous sponsors and are not caught; they
are left to the payment provider's card checks. These figures show the guard catches the patterns we simulated,
not how it does on real fraud. The browser runs the exported forest with exact parity to Python, and a failed load
refuses the sponsorship instead of skipping the check.

## Built to be used

The site is a static page of plain HTML, CSS and JavaScript with no build step. Seven end-to-end tests run every
journey on a desktop and a phone viewport (sponsoring, the free checks, the guard holding a card-testing burst, the
guard failing to load, the rescuer checker), and unit tests check that the browser models give the Python models'
answers (largest difference under 0.00001). It has a skip link, labelled regions and a native dialog for checkout,
and its one animation is off for visitors who ask for reduced motion.

## Operating cost and margin

Prices and limits were read from the providers' pages on 2026-12-15.

- **Hosting:** a first visit downloads 129 KB compressed, so 1,000 visitors use 132 MB of GitHub Pages' 100 GB
  monthly allowance (about 756,126 first visits): RM 0.
- **Predictions and guard:** in the visitor's browser, RM 0 per 1,000 users. A live site would run the guard where
  payments are confirmed, in a Cloudflare Worker whose free plan allows 100,000 requests a day; scoring took
  0.005 ms on our test machine.
- **Payments:** only the provider's fee. On a RM 70 gift that is RM 1.66 by FPX (HitPay) to RM 3.10 by
  card (Stripe), so 95.6% to 97.6% reaches the shelter.

GitHub Pages hosts this test-mode demo; its terms exclude sites mainly for commercial transactions, so a live
version would serve the same files from a host that allows payments, such as Cloudflare Pages.

## Limits and next steps

The data come from PetFinder.my's original competition period; costs and patterns may have shifted. "Over 100
days" is a floor. The model sees listing fields only; photo quality and description tone may matter too. Next: a
pilot with a few rescuers to replace simulated logs with real ones, and a monthly-sponsor option that follows a pet
until adoption.
