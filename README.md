# SEP-Sentinel: can a CubeSat digital twin help turn a particle counter into a probabilistic Mars space-weather alarm?

A small, fully simulated study. I extend the geometry/orbit side of my final-year project
(*Design and Development of a Digital Twin for a 1U CubeSat*, code private) to ask a space-environment question.

![dashboard](outputs/07_dashboard.png)

## The question
A CubeSat at Mars counts energetic particles every 10 minutes. Counts are random (Poisson), Mars blocks part of the sky,
and a Sun-ward particle beam is blocked entirely in Mars' shadow. Can a filter that uses the twin's predicted exposure
detect a solar-storm onset faster, and give honest error bars, compared with (a) the same filter without the twin and (b) a simple count threshold?

## Method (plain language)
1. **Digital-twin geometry**: circular Mars orbit, shadow and sky-blocking computed from altitude and beta angle.
2. **Simulated storms**: fast rise, slow decay; the particle direction mix changes over a few hours (beam first, more scattered later).
3. **Bayesian filter**: a probability histogram over storm strength, updated every 10 min with a Poisson likelihood.
   It *assumes a fixed 50/50 mix*, so its model is deliberately wrong. Two settings (drift, jump chance) are learned by maximum likelihood.
4. **Fair comparison**: all alarms tuned to the same false-alarm rate on storm-free windows; repeated over 5 seeds.
5. **Orbit-design map** and a **sensitivity sweep** over how beam-like the early storm is.

## Run it
```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python sep_sentinel.py            # about 1-3 minutes; add --quick for a fast test
```
Outputs go to `outputs/`. **All numbers are in `outputs/RESULTS.md`, written by the code** (this README quotes none by hand).

## Outputs
| File | What it shows |
|---|---|
| 01_digital_twin_geometry.png | orbit, shadow, predicted visibility |
| 02_typical_storm.png | storm chosen by rule: median delay |
| 03_hard_storm.png | storm starting in shadow, slow case |
| 04_alarm_speed.png | speed curves; shadow-start vs sunlit-start split |
| 05_orbit_design_map.png | median / slow-case delay and shadow share over altitude and beta |
| 06_scorecard.png | error-bar honesty, sensitivity sweep, seed stability, learned settings |
| 07_dashboard.png | summary |
| 08_belief_animation.gif, 09_alarm_race.gif | the filter updating live; the three detectors racing |
| RESULTS.md, metrics.json, *.csv | numbers and data |

## Honest limitations
- Synthetic data only; one energy channel; constant background; no detector response; beam exactly along the Sun line; circular orbits.
- Event examples are chosen by a stated rule (median / slow-and-shadow-start), not for looks.
- Check RESULTS.md for whether the twin beats the twin-blind filter; if it does not, that is the finding. The orbit-design map is noisy (finite samples), so read broad patterns only.
- Shadow share is an eclipse quantity; no thermal model is simulated.
- This is Bayesian filtering with two fitted settings, not deep learning. It is a starting point for probabilistic ML on real data.

## Possible extensions
Real SEP/particle data, energy channels, learned (neural) emulators for the storm model, non-circular orbits, instrument response, thermal coupling from the twin.
