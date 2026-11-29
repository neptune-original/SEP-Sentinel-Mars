# SEP-Sentinel

**Can a CubeSat digital twin help turn a simple particle counter into a probabilistic space-weather alarm at Mars?**

A fully simulated study that extends the orbit side of my final-year project
([Design and Development of a Digital Twin of a 1U CubeSat](https://github.com/neptune-original/Digital-Twin-of-1U-CubeSat)) into a space-environment question:
detecting solar storm particle events from noisy counts, with honest uncertainty.

> All data are **simulated**. Every number quoted by this project is written by the code (using Python) into [`RESULTS.md`](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/RESULTS.md).
> This README deliberately contains no typed results, instead gives an overall view, methodology, and summary.

---

## 1. Overview

![Dashboard](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/07_dashboard.png)

---

## 2. Simulations

**The filter learning in real time.** A virtual CubeSat orbits Mars (left), the bars show the filter's probability for each storm strength (top right), and the counts arrive bin by bin (bottom right). The dashed line is the hidden true storm level.

![Belief animation](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/08_belief_animation.gif)

**The alarm race.** Three detectors watch the same data, tuned to the same false-alarm rate. Boxes light up when each one raises an alarm.

![Alarm race](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/09_alarm_race.gif)

---

## 3. The question and the idea

A CubeSat at Mars counts energetic particles every 10 minutes. Counts are random (Poisson, like raindrops), so a weak storm can hide in noise. Two geometric facts matter:

- Mars blocks part of the sky, so fewer particles arrive from all directions.
- A Sun-ward particle beam is blocked completely while the CubeSat is in Mars' shadow.

A digital twin knows exactly when those things happen. The question: **does that knowledge make detection faster or the uncertainty more honest?**

![Twin geometry](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/01_digital_twin_geometry.png)

## 4. Method

1. **Digital-twin geometry** – circular Mars orbit from Kepler's law; shadow (cylinder model) and sky-blocking from altitude and beta angle.
2. **Simulated storms** – fast rise, slow decay; the particle direction mix changes over a few hours (beam first, more scattered later).
3. **Bayesian filter** – a histogram of probabilities over storm strength (none, then 89 log-spaced levels), updated every 10 minutes: *predict* (storms drift, small chance of a jump), then *update* (Poisson likelihood given the exposure the twin predicts).
4. **Deliberate model mismatch** – the filter assumes a fixed 50/50 particle mix; the simulated truth differs. The filter is wrong in the way real models are.
5. **Learned settings** – the drift and jump-chance settings are chosen by maximising predictive likelihood.
6. **Fair comparison** – three detectors (twin-aware Bayes, twin-blind Bayes, naive count threshold), each tuned to the same false-alarm rate on storm-free windows, repeated over several random seeds.

## 5. Results 

### A typical storm (chosen by rule: median delay, not best-looking)
![Typical storm](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/02_typical_storm.png)

### A hard storm (starts in Mars' shadow, slow case)
![Hard storm](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/03_hard_storm.png)

### Alarm speed, and whether starting in shadow matters
![Alarm speed](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/04_alarm_speed.png)

### Orbit design map (altitude x beta angle)
Noisy by construction (finite samples): read broad patterns only.

![Orbit design map](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/05_orbit_design_map.png)

### Scorecard: honesty of error bars, sensitivity, seed stability, learned settings
![Scorecard](https://github.com/neptune-original/SEP-Sentinel-Mars/blob/c30b12f1488a8e9ecde97d7c8d198f1882e50886/06_scorecard.png)

---

## 6. Limitations

- Synthetic data only; one energy channel; constant background; no detector response; beam exactly along the Sun line; circular orbits.
- Example storms are selected by a stated rule, never for looks.
- Whether the twin beats the twin-blind filter is reported in `RESULTS.md`, where from the results we found that the both filtered performed the same.
- Shadow share is an eclipse quantity; **no thermal model is simulated**.
- This is Bayesian filtering with two fitted settings, **not deep learning**; it is a baseline for probabilistic ML on real data.

## 7. Possible extensions (further work that could be potentially worked on)

Using real SEP/particle data; multiple energy channels; learned (neural) emulators of the storm model; non-circular orbits; instrument response; coupling thermal and power constraints from the twin.

## 8. Run it
(Note: Python is required for the code to run)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python sep_sentinel.py            
python sep_sentinel.py --quick    
```

Outputs are written to `outputs/`.

| File | Contents |
|---|---|
| `01_digital_twin_geometry.png` | orbit, shadow, predicted visibility |
| `02_typical_storm.png`, `03_hard_storm.png` | worked examples |
| `04_alarm_speed.png` | speed curves and shadow-start split |
| `05_orbit_design_map.png` | design study |
| `06_scorecard.png` | calibration, sensitivity, seeds, learning |
| `07_dashboard.png` | summary |
| `08_belief_animation.gif`, `09_alarm_race.gif` | animations |
| `RESULTS.md`, `metrics.json`, `*.csv` | all numbers and data |

**Important:** the images show up on GitHub only if the `outputs/` folder is uploaded with the same file names.
