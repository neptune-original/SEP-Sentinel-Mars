# SEP-Sentinel results (written automatically by sep_sentinel.py)

All data are simulated. Mean +/- standard deviation over 5 random seeds, 300 storms per seed, reference orbit 500 km / beta 20 deg. Every alarm is tuned to the same false-alarm rate (5% of storm-free 4-day windows).

| Detector | Caught within 2 h (%) | Median delay (h) | Slow-case delay, 90th pct (h) | Missed (%) |
|---|---|---|---|---|
| Twin-aware Bayes | 81 +/- 2 | 1.13 +/- 0.07 | 2.8 +/- 0.2 | 0.2 +/- 0.3 |
| Twin-blind Bayes | 81 +/- 3 | 1.13 +/- 0.07 | 2.8 +/- 0.1 | 0.1 +/- 0.3 |
| Naive count threshold | 64 +/- 3 | 1.45 +/- 0.11 | 7.0 +/- 1.3 | 4.3 +/- 1.2 |

| Estimate quality while a storm is on | Twin-aware | Twin-blind |
|---|---|---|
| Typical error of storm strength (1.00x = perfect) | 1.20x +/- 0.00 | 1.21x +/- 0.01 |
| Claimed 90% interval contains the truth (%) | 89 +/- 0 | 88 +/- 0 |

## What the numbers do and do not say

- **Bayesian filter vs count threshold:** the twin-aware filter caught 81% of storms within 2 h versus 64% for the count threshold (+17 points), consistently across seeds.
- **Does the twin's shadow knowledge help?** Twin-aware minus twin-blind: -0.3 points of storms caught within 2 h and +0.7 points of interval coverage. This is too small to separate from seed-to-seed noise (or under 2 points), so **no clear benefit was found** in this setup.
- **Honesty of the error bars:** a claimed 90% interval contained the true storm level 89% of the time (twin-aware).
- Storms that start in shadow (n=101, first seed): median delay aware 1.00 h, blind 1.00 h, naive 1.50 h.
- Storms that start in sunlight (n=199, first seed): median delay aware 1.17 h, blind 1.17 h, naive 1.50 h.
- **Orbit design:** across 56 designs, median delay ranged 0.67-1.50 h and shadow share 0-37% (the shadow share is an eclipse number; no thermal model is simulated here).
- **Beam-share sweep:** when the early storm is a pure beam, twin-aware 90% coverage is 88% versus 87% for twin-blind (first seed, 150 storms per point).

## Limits

- Synthetic storms and a simplified detector: one energy channel, constant cosmic-ray background, no detector response.
- Beam assumed to arrive exactly along the Sun line; circular orbits only; one planet-shadow model (cylinder).
- The filter has a deliberately imperfect model (fixed 50/50 beam mix) because the simulated truth changes the mix over time.
- The filter has two learned settings; this is Bayesian filtering with fitted hyper-parameters, not a deep-learning model.
- Nothing here has been tested on real spacecraft data.
