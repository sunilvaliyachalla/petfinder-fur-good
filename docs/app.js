// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// Sponsor-a-Paw front end: everything runs in the browser.
import { WaitModel, careGoal } from "./model.js";
import { Guard, hashEmail } from "./guard.js";

const DAILY_COST = { dog: 10, cat: 6 }; // RM per day; an assumption shelters can change
const MAX_SQUARES = 130;
const LATE_DAY = 100;
const RATE_LIMIT = { count: 5, windowMs: 10 * 60 * 1000 };
const MIN_FILL_MS = 2500;
const STORE = "spa.v1";
const DAY_S = 86400;

const $ = (sel, root = document) => root.querySelector(sel);
const rm = (n) => `RM ${Math.round(n).toLocaleString("en-MY")}`;

const store = {
  read() {
    let state;
    try { state = JSON.parse(localStorage.getItem(STORE)); } catch { state = null; }
    state = state && typeof state === "object" ? state : {};
    // `tries` is this browser's last 24 hours of sponsorship attempts, for the guard.
    return { sponsored: state.sponsored || {}, tries: Array.isArray(state.tries) ? state.tries : [] };
  },
  write(state) {
    try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* private mode: keep in memory */ }
  },
};

let model, labels, pets = [], saved = store.read();

function petType(p) { return p.type === "cat" ? "cat" : "dog"; }
function breedName(p) {
  const list = petType(p) === "cat" ? labels.catBreeds : labels.dogBreeds;
  return list[String(p.breed1)] || "Mixed breed";
}
// Breed names that are ordinary words go lower case mid-sentence; proper names (Siamese, Labrador Retriever) do not.
const GENERIC_BREEDS = new Set(["Mixed breed", "Domestic short hair", "Domestic medium hair", "Domestic long hair",
  "Tabby", "Calico", "Terrier", "Poodle", "Beagle"]);
function breedPhrase(p) {
  const b = breedName(p);
  return GENERIC_BREEDS.has(b) ? b.toLowerCase() : b;
}
function ageText(m) {
  m = Number(m);
  if (m < 12) return `${m} month${m === 1 ? "" : "s"}`;
  const y = Math.floor(m / 12);
  return `${y} year${y === 1 ? "" : "s"}`;
}

function enrich(p) {
  const pred = model.predict(p);
  const days = Math.max(1, Math.round(pred.days));
  const extra = saved.sponsored[p.id]?.days || 0;
  const covered = Math.min(days, (p.coveredDays || 0) + extra);
  const sponsors = (p.sponsors || 0) + (saved.sponsored[p.id]?.count || 0);
  return { ...p, pred, days, covered, sponsors, goal: careGoal(days, { type: petType(p), dailyCost: DAILY_COST }) };
}

function renderStrip(el, days, covered, just = 0) {
  const n = Math.min(MAX_SQUARES, days);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < n; i++) {
    const sq = document.createElement("i");
    if (i < covered - just) sq.className = "cov";
    else if (i < covered) { sq.className = "just"; sq.style.setProperty("--n", i - (covered - just)); }
    else if (i >= LATE_DAY) sq.className = "late";
    frag.appendChild(sq);
  }
  el.replaceChildren(frag);
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", `${days} expected days, ${covered} covered by sponsors`);
}

function legend() {
  const d = document.createElement("p");
  d.className = "legend";
  d.innerHTML = '<span>day still to cover</span><span class="k-cov">covered by a sponsor</span><span class="k-late">past 100 days</span>';
  return d;
}

function renderHero() {
  const list = pets.map(enrich).sort((a, b) => (b.days - b.covered) - (a.days - a.covered));
  const p = list[0];
  if (!p) return;
  const fig = $("#hero-pet");
  renderStrip($(".strip", fig), p.days, p.covered);
  const cap = $("figcaption", fig);
  cap.innerHTML = "";
  const name = document.createElement("strong");
  name.textContent = `${p.name}, ${breedPhrase(p)} ${petType(p)}, ${ageText(p.ageMonths)}`;
  const line = document.createElement("span");
  line.textContent = `Expected wait about ${p.days} days. ${p.covered} covered so far; ${rm((p.days - p.covered) * DAILY_COST[petType(p)])} still needed. `;
  const btn = document.createElement("button");
  btn.className = "btn";
  btn.textContent = `Sponsor ${p.name}`;
  btn.addEventListener("click", () => openPet(p.id));
  cap.append(name, line, legend(), btn);
  btn.style.marginTop = "12px";
}

function renderFeed() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  const order = $("#sort").value;
  let list = pets.map(enrich).filter((p) => kind === "all" || petType(p) === kind);
  const sorters = {
    uncovered: (a, b) => (b.days - b.covered) - (a.days - a.covered),
    wait: (a, b) => b.days - a.days,
    name: (a, b) => a.name.localeCompare(b.name),
  };
  list.sort(sorters[order]);
  const ol = $("#tags");
  const shown = showAll ? list : list.slice(0, FIRST_PAGE);
  ol.replaceChildren(...shown.map(tagFor));
  const more = $("#show-all");
  more.hidden = showAll || list.length <= FIRST_PAGE;
  more.textContent = `Show all ${list.length} pets`;
}

let showAll = false;
const FIRST_PAGE = 12;

function tagFor(p) {
  const li = document.createElement("li");
  li.className = "tag";
  const h = document.createElement("h3");
  h.textContent = p.name;
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `${breedName(p)}, ${ageText(p.ageMonths)}, ${labels.states[String(p.state)] || "Malaysia"}`;
  const wait = document.createElement("p");
  wait.className = "wait";
  wait.innerHTML = `Expected wait <b>${p.days} days</b>`;
  if (p.pred.longStay >= 0.5) {
    const flag = document.createElement("span");
    flag.className = "flag";
    flag.textContent = "Likely to wait past 100 days";
    wait.append(flag);
  }
  const strip = document.createElement("div");
  strip.className = "strip";
  renderStrip(strip, p.days, p.covered);
  const goal = document.createElement("p");
  goal.className = "goal";
  const left = Math.max(0, p.days - p.covered);
  goal.innerHTML = `<span>${p.covered} of ${p.days} days covered</span><span>${rm(left * DAILY_COST[petType(p)])} to go</span>`;
  const btn = document.createElement("button");
  btn.className = "btn";
  btn.textContent = left ? `Sponsor ${p.name}` : `${p.name} is fully covered`;
  btn.disabled = !left;
  btn.addEventListener("click", () => openPet(p.id));
  li.append(h, meta, wait, strip, goal, btn);
  return li;
}

function bandsFor(pred) {
  const box = document.createElement("div");
  box.className = "bands";
  box.setAttribute("aria-label", "Chance of each wait band");
  model.classLabels.forEach((label, i) => {
    const row = document.createElement("div");
    const pct = Math.round(pred.proba[i] * 100);
    row.innerHTML = `<span>${label}</span><span class="bar"><i style="width:${pct}%"></i></span><span>${pct}%</span>`;
    box.append(row);
  });
  return box;
}

// ---- sponsorship (test mode) ----

function openPet(id) {
  const base = pets.find((x) => x.id === id);
  if (!base) return;
  const p = enrich(base);
  const dialog = $("#pet-dialog");
  const body = $(".dialog-body", dialog);
  const perDay = DAILY_COST[petType(p)];
  const left = Math.max(0, p.days - p.covered);
  const options = [
    { days: Math.min(7, left) || 7, label: "Cover a week" },
    { days: Math.min(30, left) || 30, label: "Cover a month" },
    { days: left || 30, label: "Cover every remaining day" },
  ];
  body.innerHTML = "";
  const title = document.createElement("h2");
  title.id = "pet-title";
  title.textContent = p.name;
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `${breedName(p)} ${petType(p)}, ${ageText(p.ageMonths)}, ${labels.states[String(p.state)] || "Malaysia"}. ${p.rescuer}.`;
  const desc = document.createElement("p");
  desc.textContent = p.description;
  const why = document.createElement("p");
  why.innerHTML = `The model expects ${p.name} to wait about <b>${p.days} days</b>. At ${rm(perDay)} a day for food and basic vet care, that is ${rm(p.days * perDay)}. ${p.sponsors} sponsor${p.sponsors === 1 ? " has" : "s have"} covered ${p.covered} days.`;
  const strip = document.createElement("div");
  strip.className = "strip strip-lg";
  renderStrip(strip, p.days, p.covered);

  const choices = document.createElement("div");
  choices.className = "choices";
  let chosen = options[0];
  options.forEach((o, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "choice";
    b.setAttribute("aria-pressed", String(i === 0));
    b.innerHTML = `<b>${rm(o.days * perDay)}</b>${o.label} (${o.days} days)`;
    b.addEventListener("click", () => {
      chosen = o;
      choices.querySelectorAll(".choice").forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      pay.textContent = `Sponsor ${o.days} days for ${rm(o.days * perDay)} (test mode)`;
    });
    choices.append(b);
  });

  const form = document.createElement("form");
  form.className = "checkout";
  form.noValidate = true;
  form.innerHTML = `
    <label>Email for the receipt <input name="email" type="email" autocomplete="email" required></label>
    <label class="hp" aria-hidden="true">Website <input name="website" tabindex="-1" autocomplete="off"></label>`;
  const pay = document.createElement("button");
  pay.className = "btn";
  pay.type = "submit";
  pay.textContent = `Sponsor ${chosen.days} days for ${rm(chosen.days * perDay)} (test mode)`;
  const msg = document.createElement("p");
  msg.setAttribute("role", "status");
  form.append(pay, msg);
  const opened = Date.now();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const amount = chosen.days * perDay;
    const now = Date.now();
    const attempt = { t: now / 1000, amount, fill: now - opened, email: hashEmail(form.email.value), pet: p.id };
    const problem = checkSponsorship(form, opened, amount);
    if (problem) {
      logTry({ ...attempt, ok: false });
      msg.className = "notice err";
      msg.textContent = problem;
      return;
    }
    pay.disabled = true;
    let verdict;
    try {
      verdict = (await loadGuard()).assess(recentTries(attempt.t), attempt);
    } catch (err) {
      pay.disabled = false;
      msg.className = "notice err";
      msg.textContent = `The safety check could not load (${err.message}), so this sponsorship was not taken. Try again in a moment.`;
      return;
    }
    logTry({ ...attempt, ok: true, held: verdict.held });
    if (verdict.held) {
      msg.className = "notice hold";
      const why = verdict.reasons.length ? verdict.reasons.slice(0, 3).join("; ") : "this pattern of sponsorships is unusual";
      msg.textContent = `Held for review: ${why}. A volunteer checks held sponsorships within a day, and nothing is charged before then. Test mode: no money moved.`;
      return;
    }
    record(p.id, chosen.days, amount);
    const after = enrich(base);
    renderStrip(strip, after.days, after.covered, Math.min(chosen.days, after.covered));
    msg.className = "notice";
    msg.textContent = `Sponsored in test mode. ${after.name}'s next ${chosen.days} days are covered. No money moved.`;
    pay.disabled = true;
    renderFeed();
    renderHero();
  });

  body.append(title, meta, why, strip, legend(), bandsFor(p.pred), desc, choices, form);
  if (!left) {
    choices.remove();
    form.remove();
    const done = document.createElement("p");
    done.className = "notice";
    done.textContent = `Every expected day for ${p.name} is covered. Thank you, sponsors.`;
    body.append(done);
  }
  dialog.showModal();
}

/** Abuse safeguards that cost nothing to run: honeypot, fill time, rate limit, sane amounts. */
function checkSponsorship(form, opened, amount) {
  const data = new FormData(form);
  if (String(data.get("website") || "").trim()) return "This sponsorship could not be accepted.";
  if (Date.now() - opened < MIN_FILL_MS) return "That was quicker than a person can fill the form. Please try again.";
  const email = String(data.get("email") || "").trim();
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email)) return "Enter an email address for the receipt, such as name@example.com.";
  if (amount < 5 || amount > 2000) return "Sponsorships run from RM 5 to RM 2,000 at a time.";
  const now = Date.now() / 1000;
  const recent = saved.tries.filter((a) => a.ok && now - a.t < RATE_LIMIT.windowMs / 1000);
  if (recent.length >= RATE_LIMIT.count) return "Too many sponsorships from this browser in 10 minutes. Try again later.";
  return "";
}

/** This browser's tries from the last 24 hours, oldest first. */
function recentTries(now = Date.now() / 1000) {
  return saved.tries.filter((a) => now - a.t < DAY_S).sort((a, b) => a.t - b.t);
}

function logTry(attempt) {
  saved.tries = [...recentTries(attempt.t), attempt];
  store.write(saved);
}

let guardPromise;
/** The guard model (about 130 KB) loads after the page, and once. */
function loadGuard() {
  guardPromise ||= fetch("model/guard.json")
    .then((res) => {
      if (!res.ok) throw new Error(`guard model HTTP ${res.status}`);
      return res.json();
    })
    .then((json) => new Guard(json))
    .catch((err) => {
      guardPromise = undefined; // let the next try fetch again
      throw err;
    });
  return guardPromise;
}

function record(id, days, amount) {
  const s = saved.sponsored[id] || { days: 0, count: 0, amount: 0 };
  saved.sponsored[id] = { days: s.days + days, count: s.count + 1, amount: s.amount + amount };
  store.write(saved);
}

// ---- rescuer checker ----

function fillSelect(select, entries, selected) {
  select.replaceChildren(...entries.map(([value, text]) => {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = text;
    if (String(value) === String(selected)) o.selected = true;
    return o;
  }));
}

function setupChecker() {
  const form = $("#listing");
  const breeds = () => Object.entries(form.type.value === "cat" ? labels.catBreeds : labels.dogBreeds);
  fillSelect(form.breed1, breeds(), form.type.value === "cat" ? 266 : 307);
  fillSelect(form.color1, Object.entries(labels.colors), 1);
  fillSelect(form.state, Object.entries(labels.states), 41326);
  form.type.addEventListener("change", () => fillSelect(form.breed1, breeds(), form.type.value === "cat" ? 266 : 307));
  const update = () => renderCheck(Object.fromEntries(new FormData(form)));
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  update();
}

function renderCheck(pet) {
  const out = $("#listing-result");
  const pred = model.predict(pet);
  const days = Math.max(1, Math.round(pred.days));
  const type = pet.type === "cat" ? "cat" : "dog";
  out.innerHTML = "";
  const big = document.createElement("p");
  big.className = "big";
  big.textContent = `${days} days`;
  const band = document.createElement("p");
  band.className = "band";
  band.textContent = `Expected wait. Most likely band: ${pred.band}. Chance of waiting past 100 days: ${Math.round(pred.longStay * 100)}%.`;
  const strip = document.createElement("div");
  strip.className = "strip";
  renderStrip(strip, days, 0);
  const goal = document.createElement("p");
  goal.textContent = `Care goal while waiting: ${rm(days * DAILY_COST[type])} at ${rm(DAILY_COST[type])} a day.`;
  const tipsTitle = document.createElement("h3");
  tipsTitle.textContent = "Changes that shorten the wait";
  const tips = document.createElement("ul");
  tips.className = "tips";
  const list = model.whatIf(pet).slice(0, 4);
  if (!list.length) {
    const li = document.createElement("li");
    li.textContent = "This listing already has what the model looks for.";
    tips.append(li);
  }
  list.forEach((t) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${t.label}</span><b>${Math.round(t.daysSaved)} day${Math.round(t.daysSaved) === 1 ? "" : "s"} sooner</b>`;
    tips.append(li);
  });
  const note = document.createElement("p");
  note.className = "fine";
  note.textContent = "Estimates from listing patterns, not promises: a real person still has to fall in love.";
  out.append(big, band, strip, goal, bandsFor(pred), tipsTitle, tips, note);
}

function renderModelCard(sizeKb) {
  const m = model.json.metrics || {};
  const rows = [
    ["Trained on", `${(model.json.trained_rows || 0).toLocaleString("en-MY")} PetFinder.my listings`],
    ["Spots likely 100+ day waits (AUC)", m.long_stay_auc?.toFixed(2)],
    ["Wait-band agreement (QWK)", m.qwk?.toFixed(2)],
    ["Typical error in days", m.days_mae ? `${Math.round(m.days_mae)} days` : ""],
  ];
  const dl = $("#model-card dl");
  dl.replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v || "n/a";
    return [dt, dd];
  }));
  document.querySelectorAll("[data-trained-rows]").forEach((el) => (el.textContent = (model.json.trained_rows || 0).toLocaleString("en-MY")));
  document.querySelectorAll("[data-model-size]").forEach((el) => (el.textContent = `${sizeKb} KB`));
}

async function main() {
  const [modelRes, petsRes, labelsRes] = await Promise.all([
    fetch("model/model.json"), fetch("data/pets.json"), fetch("data/labels.json"),
  ]);
  const modelText = await modelRes.text();
  model = new WaitModel(JSON.parse(modelText));
  pets = (await petsRes.json()).pets;
  labels = await labelsRes.json();
  renderModelCard(Math.round(modelText.length / 1024));
  renderHero();
  renderFeed();
  document.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener("change", renderFeed));
  $("#sort").addEventListener("change", renderFeed);
  $("#show-all").addEventListener("click", () => { showAll = true; renderFeed(); });
  setupChecker();
  fetch("data/costs.json")
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
    .then(renderCosts, (err) => {
      $("#costs tbody").replaceChildren(row("Costs", `The cost figures could not load (${err.message}). Reload to try again.`));
    });
  loadGuard().then(renderGuardCard, (err) => {
    $("#guard-card dl").replaceChildren(Object.assign(document.createElement("dd"), {
      textContent: `The guard model could not load (${err.message}); sponsorships wait until it does.`,
    }));
  });
}

function row(head, text) {
  const tr = document.createElement("tr");
  const th = document.createElement("th"); th.scope = "row"; th.textContent = head;
  const td = document.createElement("td"); td.textContent = text;
  tr.append(th, td);
  return tr;
}

/** The cost table, from docs/data/costs.json (written by ml/cost_model.py from measured sizes and published prices). */
function renderCosts(c) {
  const n = (v) => Number(v).toLocaleString("en-MY");
  const ms = (v) => (v < 0.1 ? v.toFixed(3) : v.toFixed(1));
  const t = c.guard_live.measured_ms;
  const gift = c.gifts.find((g) => g.amount_rm === 70) || c.gifts[0];
  $("#costs tbody").replaceChildren(
    row("Hosting", `Static files: RM 0. A first visit downloads ${c.first_visit.kb_gzip} KB, so 1,000 visitors use ${c.per_1000_users.download_mb} MB of GitHub Pages' 100 GB a month (about ${n(c.first_visits_within_pages_allowance)} first visits).`),
    row("Predictions", `In the visitor's browser: RM 0 per 1,000 users. The model loads in ${ms(t.wait_model_load_ms)} ms and answers in ${ms(t.wait_model_predict_ms)} ms on our test machine.`),
    row("Abuse checks", `In the browser for this demo. Live: a Cloudflare Worker, free for up to ${n(c.guard_live.free_sponsorship_checks_per_day)} checks a day; a check takes ${ms(t.guard_score_ms)} ms after a ${ms(t.guard_load_ms)} ms model load, inside the free plan's ${c.guard_live.cpu_limit_ms} ms.`),
    row("Payments", `Only the provider's fee: on a RM ${gift.amount_rm} gift, RM ${gift.fee_fpx_rm.toFixed(2)} by FPX (HitPay) to RM ${gift.fee_card_rm.toFixed(2)} by card (Stripe), so ${gift.to_shelter_card_pct}% to ${gift.to_shelter_fpx_pct}% reaches the shelter. Test mode here.`),
  );
  const p = $("#costs-sources");
  p.replaceChildren(`Prices and limits read on ${c.checked} from `);
  const names = { github_pages: "GitHub Pages limits", cloudflare_workers: "Cloudflare Workers pricing", stripe_my: "Stripe Malaysia", hitpay_my_fpx: "HitPay Malaysia" };
  Object.entries(c.sources).forEach(([key, src], i, all) => {
    const link = document.createElement("a");
    link.href = src.url; link.textContent = names[key] || key; link.rel = "noopener";
    p.append(link, i < all.length - 2 ? ", " : i === all.length - 2 ? " and " : ". ");
  });
  p.append("GitHub Pages hosts this test-mode demo; its terms exclude sites mainly for commercial transactions, so a live version would serve the same files from a host that allows payments, such as Cloudflare Pages, where static files are free.");
}

function renderGuardCard(guard) {
  const m = guard.json.metrics || {};
  const pct = (v) => (v == null ? "n/a" : `${v < 0.1 ? (v * 100).toFixed(1) : Math.round(v * 100)}%`);
  const rows = [
    ["Simulated abuse held for review", pct(m.recall)],
    ["Ordinary sponsors held by mistake", pct(m.false_hold_rate)],
  ];
  $("#guard-card dl").replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    return [dt, dd];
  }));
}

main().catch((err) => {
  const box = document.createElement("p");
  box.className = "notice err";
  box.textContent = `The page could not load its model or listings (${err.message}). Reload to try again.`;
  document.querySelector("main").prepend(box);
});
