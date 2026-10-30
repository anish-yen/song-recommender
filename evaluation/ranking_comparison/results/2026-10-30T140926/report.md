# Ranking comparison

Generated 2026-10-30T14:09:35 from `inputs.json`. Seed: **Crystal Echoes** — Sergey Cheremisinov (`fma-124873`). k=10, artist cap 2, filters none.

Model scores show what each method optimises. They do not say which list sounds better — use `listening.html` for that.

## Methods

- **seed_pool** — seed pool: the seed's nearest N, ranked by text cosine. Code `WORKTREE` @ `404105c`. score = text cosine, among the seed's 200 nearest tracks only (seed rank decides eligibility, not order). Diversity: MMR λ=0.7 over a candidate pool of max(k, 50).
- **zscore_sum** — combined: z(text cosine) + z(seed cosine) over the whole catalog. Code `origin/feature/recommendation-integration` @ `7db0e83`. score = 1 × z(text cosine) + 1 × z(seed cosine); each z-score is over the whole catalog (mean 0, sd 1). Diversity: MMR λ=0.7 over a candidate pool of max(k, 50).

Column notes: *text/seed rank* = rank among all other catalog tracks by that cosine alone; *before div.* = position in the method's own order; *after div.* = position shown to the user; *gap to next* = this track's score minus the next track's score in the method's own order (before diversity).

## `text-calm` — text only: "calm piano at night"

Both methods return the identical list (this path did not change).

| after div. | before div. | track | text cos | seed cos | ranking score | gap to next (before div.) | text rank | seed rank |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Moments Of Life — Andrea Carri | 0.3526 | 0.6879 | 0.3526 | 0.0084 | 1 | 263 |
| 2 | 2 | Escape — Christian Flanders | 0.3443 | 0.8143 | 0.3443 | 0.0050 | 2 | 22 |
| 3 | 3 | Crystal Echoes — Sergey Cheremisinov | 0.3393 | 1.0000 | 0.3393 | 0.0024 | 3 | None |
| 4 | 4 | Old Allу — Sergey Cheremisinov | 0.3369 | 0.9108 | 0.3369 | 0.0150 | 4 | 1 |
| 5 | 5 | Silas — Christian Flanders | 0.3219 | 0.7132 | 0.3219 | 0.0064 | 6 | 180 |
| 6 | 6 | Rise — Igor Khabarov | 0.3155 | 0.7837 | 0.3155 | 0.0015 | 7 | 45 |
| 7 | 7 | Olivia — Hyson | 0.3139 | 0.8002 | 0.3139 | 0.0000 | 9 | 30 |
| 8 | 8 | Soulmates — Lee Rosevere | 0.3139 | 0.6944 | 0.3139 | 0.0007 | 10 | 243 |
| 9 | 9 | The Dream Room — happiness in aeroplanes | 0.3132 | 0.7398 | 0.3132 | 0.0045 | 11 | 117 |
| 10 | 10 | Close To The Distance — Scott Holmes | 0.3087 | 0.8084 | 0.3087 | — | 12 | 25 |

## `seed-only` — seed only

Both methods return the identical list (this path did not change).

| after div. | before div. | track | text cos | seed cos | ranking score | gap to next (before div.) | text rank | seed rank |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Old Allу — Sergey Cheremisinov | — | 0.9108 | 0.9108 | 0.0294 | — | 1 |
| 2 | 3 | Here At Last — Andrew Seistrup | — | 0.8784 | 0.8784 | 0.0064 | — | 3 |
| 3 | 2 | Drown in Mirrors — Sergey Cheremisinov | — | 0.8814 | 0.8814 | 0.0030 | — | 2 |
| 4 | 4 | The Run — Alex Mason | — | 0.8720 | 0.8720 | 0.0042 | — | 4 |
| 5 | 5 | All Will See — Hyson | — | 0.8678 | 0.8678 | 0.0125 | — | 5 |
| 6 | 6 | They Made Me Monster — Aaron Mist | — | 0.8553 | 0.8553 | 0.0006 | — | 7 |
| 7 | 7 | Lost Planet — Alex Mason | — | 0.8547 | 0.8547 | 0.0128 | — | 8 |
| 8 | 8 | Burning Forest — Aaron Mist | — | 0.8419 | 0.8419 | 0.0056 | — | 9 |
| 9 | 9 | CNUNU — XPURM | — | 0.8363 | 0.8363 | 0.0030 | — | 10 |
| 10 | 11 | Strade — Andrea Carri | — | 0.8322 | 0.8322 | — | — | 12 |

## `blend-calm` — text + seed: "calm piano at night"

### seed_pool

Top 10 text rank median 7.0, worst 15; seed rank median 43.0, worst 191 (of 7992).

| after div. | before div. | track | text cos | seed cos | z text | z seed | ranking score | gap to next (before div.) | text rank | seed rank | rank in seed pool |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Escape — Christian Flanders | 0.3443 | 0.8143 | 3.47 | 2.75 | 0.3443 | 0.0073 | 2 | 22 | 1 of 200 |
| 2 | 2 | Old Allу — Sergey Cheremisinov | 0.3369 | 0.9108 | 3.40 | 3.34 | 0.3369 | 0.0046 | 3 | 1 | 2 of 200 |
| 3 | 3 | Labyrinth — Sergey Cheremisinov | 0.3323 | 0.7866 | 3.35 | 2.57 | 0.3323 | 0.0103 | 4 | 41 | 3 of 200 |
| 4 | 4 | Silas — Christian Flanders | 0.3219 | 0.7132 | 3.26 | 2.12 | 0.3219 | 0.0064 | 5 | 180 | 4 of 200 |
| 5 | 6 | Olivia — Hyson | 0.3139 | 0.8002 | 3.18 | 2.66 | 0.3139 | 0.0007 | 8 | 30 | 6 of 200 |
| 6 | 5 | Rise — Igor Khabarov | 0.3155 | 0.7837 | 3.19 | 2.56 | 0.3155 | 0.0015 | 6 | 45 | 5 of 200 |
| 7 | 7 | The Dream Room — happiness in aeroplanes | 0.3132 | 0.7398 | 3.17 | 2.29 | 0.3132 | 0.0045 | 10 | 117 | 7 of 200 |
| 8 | 9 | The big out there — krackatoa | 0.3055 | 0.7666 | 3.10 | 2.45 | 0.3055 | 0.0041 | 12 | 69 | 9 of 200 |
| 9 | 8 | Close To The Distance — Scott Holmes | 0.3087 | 0.8084 | 3.13 | 2.71 | 0.3087 | 0.0032 | 11 | 25 | 8 of 200 |
| 10 | 10 | Moments — BenJamin Banger | 0.3014 | 0.7089 | 3.06 | 2.09 | 0.3014 | — | 15 | 191 | 10 of 200 |

### zscore_sum

Top 10 text rank median 12.5, worst 42; seed rank median 6.5, worst 45 (of 7992).

| after div. | before div. | track | text cos | seed cos | z text | z seed | ranking score | gap to next (before div.) | text rank | seed rank |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Old Allу — Sergey Cheremisinov | 0.3369 | 0.9108 | 3.40 | 3.34 | 6.7410 | 0.4950 | 3 | 1 |
| 2 | 2 | Drown in Mirrors — Sergey Cheremisinov | 0.3039 | 0.8814 | 3.08 | 3.16 | 6.2460 | 0.0332 | 14 | 2 |
| 3 | 3 | Escape — Christian Flanders | 0.3443 | 0.8143 | 3.47 | 2.75 | 6.2128 | 0.2428 | 2 | 22 |
| 4 | 4 | The Run — Alex Mason | 0.2809 | 0.8720 | 2.87 | 3.10 | 5.9700 | 0.0613 | 34 | 4 |
| 5 | 5 | Here At Last — Andrew Seistrup | 0.2702 | 0.8784 | 2.77 | 3.14 | 5.9088 | 0.0137 | 42 | 3 |
| 6 | 9 | Olivia — Hyson | 0.3139 | 0.8002 | 3.18 | 2.66 | 5.8386 | 0.0789 | 8 | 30 |
| 7 | 6 | All Will See — Hyson | 0.2757 | 0.8678 | 2.82 | 3.08 | 5.8951 | 0.0119 | 38 | 5 |
| 8 | 8 | Close To The Distance — Scott Holmes | 0.3087 | 0.8084 | 3.13 | 2.71 | 5.8403 | 0.0017 | 11 | 25 |
| 9 | 7 | Lost Planet — Alex Mason | 0.2830 | 0.8547 | 2.89 | 3.00 | 5.8832 | 0.0428 | 31 | 8 |
| 10 | 11 | Rise — Igor Khabarov | 0.3155 | 0.7837 | 3.19 | 2.56 | 5.7511 | — | 6 | 45 |

Overlap: 5 of 10 tracks appear in both lists.

## `text-contrast` — text only: "aggressive heavy metal with loud drums"

Both methods return the identical list (this path did not change).

| after div. | before div. | track | text cos | seed cos | ranking score | gap to next (before div.) | text rank | seed rank |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Hundred Years in Helheim — Tri-Tachyon | 0.4742 | 0.3016 | 0.4742 | 0.0035 | 1 | 5223 |
| 2 | 2 | Left on Deimos — Tri-Tachyon | 0.4707 | 0.2943 | 0.4707 | 0.0124 | 2 | 5356 |
| 3 | 3 | In A Graveyard On Halloween Night — Did You Just Hex Me? | 0.4583 | 0.2845 | 0.4583 | 0.0018 | 3 | 5537 |
| 4 | 4 | Biopsja Duszy — Metalmorphosis | 0.4565 | 0.1406 | 0.4565 | 0.0077 | 4 | 7430 |
| 5 | 5 | Dead Elements — Angstbreaker | 0.4489 | 0.1786 | 0.4489 | 0.0022 | 5 | 7086 |
| 6 | 7 | Узник — Brutal Whiskers | 0.4457 | 0.3134 | 0.4457 | 0.0029 | 7 | 4976 |
| 7 | 6 | Meat — Kubark | 0.4466 | 0.3446 | 0.4466 | 0.0009 | 6 | 4371 |
| 8 | 8 | Heist — Bloodgod | 0.4428 | 0.2002 | 0.4428 | 0.0006 | 8 | 6812 |
| 9 | 12 | NanowaR — NanowaR Of Steel | 0.4378 | 0.2836 | 0.4378 | — | 12 | 5556 |
| 10 | 10 | With These Flames — The One They Fear | 0.4406 | 0.2818 | 0.4406 | — | 10 | 5596 |

## `blend-contrast` — text + seed: "aggressive heavy metal with loud drums"

### seed_pool

Top 10 text rank median 377.5, worst 488; seed rank median 119.0, worst 200 (of 7992).

| after div. | before div. | track | text cos | seed cos | z text | z seed | ranking score | gap to next (before div.) | text rank | seed rank | rank in seed pool |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | I Want You'll be Proud of Me — Aaron Mist | 0.2459 | 0.7317 | 2.62 | 2.24 | 0.2459 | 0.0278 | 182 | 137 | 1 of 200 |
| 2 | 2 | Raid On The Camp — Alex Mason | 0.2181 | 0.7078 | 2.32 | 2.09 | 0.2181 | 0.0179 | 239 | 192 | 2 of 200 |
| 3 | 3 | It's Time To Go — Alex Mason | 0.2001 | 0.7221 | 2.13 | 2.18 | 0.2001 | 0.0091 | 287 | 156 | 3 of 200 |
| 4 | 4 | Olivia — Hyson | 0.1910 | 0.8002 | 2.03 | 2.66 | 0.1910 | 0.0176 | 313 | 30 | 4 of 200 |
| 5 | 7 | 11 strANGE Ls — Mark Neil | 0.1718 | 0.7568 | 1.82 | 2.39 | 0.1718 | 0.0035 | 384 | 81 | 7 of 200 |
| 6 | 6 | Concrete Clock — Cory Gray | 0.1723 | 0.7208 | 1.83 | 2.17 | 0.1723 | 0.0005 | 383 | 162 | 6 of 200 |
| 7 | 5 | Revenge — Aaron Mist | 0.1735 | 0.8277 | 1.84 | 2.83 | 0.1735 | 0.0012 | 372 | 15 | 5 of 200 |
| 8 | 9 | Devastation and Revenge — Kevin MacLeod | 0.1682 | 0.7559 | 1.78 | 2.39 | 0.1682 | 0.0173 | 400 | 83 | 9 of 200 |
| 9 | 8 | Way Out Of This — Evgeny Teilor | 0.1683 | 0.7479 | 1.79 | 2.34 | 0.1683 | 0.0001 | 397 | 101 | 8 of 200 |
| 10 | 10 | Snow Fight — Jan Morgenstern | 0.1509 | 0.7039 | 1.60 | 2.06 | 0.1509 | — | 488 | 200 | 10 of 200 |

### zscore_sum

Top 10 text rank median 58.0, worst 553; seed rank median 1011.5, worst 5356 (of 7992).

| after div. | before div. | track | text cos | seed cos | z text | z seed | ranking score | gap to next (before div.) | text rank | seed rank |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | Autogenic — Kubark | 0.4205 | 0.4745 | 4.49 | 0.64 | 5.1311 | 0.0166 | 14 | 2001 |
| 2 | 2 | One Enemy Among Twenty-Five Million Friends — Cloudkicker | 0.3698 | 0.5596 | 3.94 | 1.17 | 5.1144 | 0.2426 | 47 | 1070 |
| 3 | 4 | I Want You'll be Proud of Me — Aaron Mist | 0.2459 | 0.7317 | 2.62 | 2.24 | 4.8524 | 0.1635 | 182 | 137 |
| 4 | 3 | Heaven In Your Mouth — intouch | 0.3401 | 0.5717 | 3.63 | 1.25 | 4.8718 | 0.0194 | 69 | 953 |
| 5 | 5 | Olivia — Hyson | 0.1910 | 0.8002 | 2.03 | 2.66 | 4.6889 | 0.0179 | 313 | 30 |
| 6 | 7 | Hundred Years in Helheim — Tri-Tachyon | 0.4742 | 0.3016 | 5.06 | -0.43 | 4.6367 | 0.0210 | 1 | 5223 |
| 7 | 6 | Revenge — Aaron Mist | 0.1735 | 0.8277 | 1.84 | 2.83 | 4.6711 | 0.0344 | 372 | 15 |
| 8 | 8 | The Run — Alex Mason | 0.1427 | 0.8720 | 1.51 | 3.10 | 4.6157 | 0.0084 | 553 | 4 |
| 9 | 9 | Meat — Kubark | 0.4466 | 0.3446 | 4.77 | -0.16 | 4.6073 | 0.0536 | 6 | 4371 |
| 10 | 10 | Left on Deimos — Tri-Tachyon | 0.4707 | 0.2943 | 5.03 | -0.47 | 4.5537 | — | 2 | 5356 |

Overlap: 3 of 10 tracks appear in both lists.

## Why one track beats another

### Escape vs Old Ally — case `text-calm`

**seed_pool** (fma-138025: #2, fma-134580: #4)

- text cosine: 0.3443 vs 0.3369 (Δ 0.0073); text rank 2 vs 4
- seed cosine: 0.8143 vs 0.9108 (Δ -0.0966); seed rank 22 vs 1
- text-only: ordered by text cosine alone (Δ 0.0073)

**zscore_sum** (fma-138025: #2, fma-134580: #4)

- text cosine: 0.3443 vs 0.3369 (Δ 0.0073); text rank 2 vs 4
- seed cosine: 0.8143 vs 0.9108 (Δ -0.0966); seed rank 22 vs 1
- text-only: ordered by text cosine alone (Δ 0.0073)

### Escape vs Old Ally — case `blend-calm`

**seed_pool** (fma-138025: #1, fma-134580: #2)

- text cosine: 0.3443 vs 0.3369 (Δ 0.0073); text rank 2 vs 3
- seed cosine: 0.8143 vs 0.9108 (Δ -0.0966); seed rank 22 vs 1
- seed pool (200): eligible = ['fma-138025', 'fma-134580']; inside the pool only the text cosine orders them (Δ 0.0073)

**zscore_sum** (fma-138025: #3, fma-134580: #1)

- text cosine: 0.3443 vs 0.3369 (Δ 0.0073); text rank 2 vs 3
- seed cosine: 0.8143 vs 0.9108 (Δ -0.0966); seed rank 22 vs 1
- z-sum contributions to the score difference: text +0.069, seed -0.598, total -0.528

Word associations shown on the site (per-word percentiles) are model associations for each word alone; they are not a decomposition of the full-query score above. Tempo values come from a beat tracker that can read half or double time.
