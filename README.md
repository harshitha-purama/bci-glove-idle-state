# When should a BCI glove do nothing?

A brain-controlled rehabilitation glove should move when the patient imagines moving, and stay still when they rest. This project rebuilds a motor-imagery EEG decoder from scratch, runs it continuously, and measures how often it fires by mistake, with and without a rest detector.

It is based on the decoder described in Cheng et al. (2020), a stroke rehabilitation study that used EEG to control a soft robotic glove.

> **Healthy participants only.** The study's patient EEG is not public, so everything here uses BCI Competition IV dataset 2a. No patient or glove was involved.

## Main result

Trained on one session and tested on a separate session from another day, for 9 participants with 144 left/right-hand trials each:

| Measure (mean across participants) | Decoder alone | With rest gate |
|---|---|---|
| Trials with a false trigger during rest | 84.1% | **14.6%** |
| First trigger after the cue is correct | **78.5%** | 64.0% |
| Correct trigger at any point after the cue | **88.1%** | 68.4% |
| Time from cue to correct decision | **2.9 s** | 3.2 s |

The gate cut false triggers for all 9 participants, but it also missed more real attempts for all 9. The spread is wide: with the gate, false triggers ranged from 6% to 45% and first-trigger accuracy from 28% to 94%.

![False triggers and detection rate for each participant, with and without the gate](results/online_simulation_comparison.png)

*"Detection rate" in the figure is the third row of the table: a correct trigger at any point after the cue.*

<details>
<summary>Results for each participant</summary>

| Participant | False triggers, alone | False triggers, gated | First trigger correct, alone | First trigger correct, gated | Any correct trigger, alone | Any correct trigger, gated |
|---|---|---|---|---|---|---|
| A01 | 88% | 8% | 87% | 70% | 97% | 74% |
| A02 | 59% | 6% | 51% | 28% | 62% | 30% |
| A03 | 88% | 13% | 97% | 94% | 99% | 95% |
| A04 | 85% | 8% | 69% | 58% | 83% | 67% |
| A05 | 85% | 45% | 85% | 74% | 91% | 79% |
| A06 | 74% | 19% | 51% | 40% | 75% | 47% |
| A07 | 83% | 8% | 85% | 79% | 94% | 87% |
| A08 | 95% | 16% | 93% | 71% | 99% | 74% |
| A09 | 99% | 8% | 88% | 60% | 94% | 64% |

Full values, including decision times, are in [`results/online_simulation.csv`](results/online_simulation.csv).

</details>

## Why the plain decoder fires at rest

A left/right classifier has no way to answer "neither". Its two probabilities always add up to one, so even at rest it can look confident about one hand. Normal offline accuracy hides this, because every test trial contains imagined movement.

The gate is a second decoder, trained to separate rest from imagined movement. The glove triggers only when the gate detects imagery **and** the left/right decoder is confident.

## Method

**Decoder.** Filter bank common spatial patterns (FBCSP), written with NumPy and SciPy: nine 4 Hz bands from 4 to 40 Hz, spatial filters for each band, log-variance features, selection of the 4 most informative features, then linear discriminant analysis (LDA).

**Continuous simulation**

- A 2 s window moves along the test recording in 0.2 s steps.
- A trigger needs 3 windows in a row that agree on one hand with at least 0.7 confidence. The gate also needs at least 0.7.
- **False trigger:** a full trigger during the 3.4 s before the cue.
- **After the cue:** the 6 s that follow are searched for triggers.
- **Decision time** is measured to the end of the last window needed, so the fastest possible decision is 2.4 s.

**Train/test split.** Both decoders are trained only on the first session. Every number in the main result comes from the second.

### Offline check

In 10-fold cross-validation on the first session, left/right accuracy averages about 82% (naive Bayes 81.7%, LDA 81.9%, linear SVM 82.1%). Participants 2, 4 and 6 are the hardest, at 51% to 68%.

![Offline accuracy for each participant](results/accuracy_by_subject.png)

### Correction to earlier results

An earlier version of this README reported false triggers falling from 79% to 13%, with decisions in under a second. That evaluation had three problems:

1. Decision time was measured to the start of the window instead of the end.
2. False triggers were scored on a single window, without the 3-in-a-row rule.
3. A correct trigger still counted if a wrong one came first.

The numbers above fix all three. The gate's benefit held up, but real decisions take about 3 seconds.

## Limitations

- Results from healthy participants may not carry over to people with stroke, whose EEG can differ.
- "Rest" is the short gap before each cue, which includes the fixation cross and warning tone. It is not the same as long, natural rest.
- 14.6% is per 3.4 s rest period. Over minutes of real use, false triggers would add up, so this is still too many for a real device.
- First-trigger accuracy looks only at the time after the cue. It does not count triggers that already happened during rest.
- The rest and post-cue periods differ in length, so their rates should not be compared directly.
- The 0.7 thresholds were fixed by hand, not tuned. A full trade-off curve has not been measured.
- This is a simulation on recorded data, not a live system.

## Run it

**In the browser:** [open the notebook in Colab](https://colab.research.google.com/github/harshitha-purama/bci-glove-idle-state/blob/main/notebooks/rerun_online_simulation.ipynb) and choose **Runtime > Run all**. It reruns the continuous simulation, and first checks that the rest period stays clear of the previous trial.

**Locally:**

```bash
git clone https://github.com/harshitha-purama/bci-glove-idle-state.git
cd bci-glove-idle-state
pip install -r requirements.txt
python -m pytest tests

python scripts/run_benchmark.py           # offline check; downloads the data on first run
python scripts/plot_results.py
python scripts/run_online_simulation.py   # main result
python scripts/plot_online_simulation.py
```

## Repository layout

```
src/bci_glove/    data loading, filter bank, FBCSP, cross-validation, continuous simulation
scripts/          run the analyses and make the figures
notebooks/        Colab notebook that reruns the continuous simulation
tests/            tests on synthetic signals
results/          result tables and figures
```

## Next steps

- Test the gate on EEG from people with stroke.
- Measure the full trade-off between false triggers and missed attempts by varying both thresholds.
- Report false triggers per minute over longer rest periods.

## References

- Cheng N, Phua KS, Lai HS, et al. (2020). Brain-Computer Interface-Based Soft Robotic Glove Rehabilitation for Stroke. *IEEE Transactions on Biomedical Engineering*, 67(12), 3339-3351. [doi:10.1109/TBME.2020.2984003](https://doi.org/10.1109/TBME.2020.2984003)
- Ang KK, Chin ZY, Zhang H, Guan C (2008). Filter Bank Common Spatial Pattern (FBCSP) in Brain-Computer Interface. *IJCNN 2008*.
- Data: BCI Competition IV dataset 2a, loaded through [MOABB](https://github.com/NeuroTechX/moabb) as `BNCI2014_001`.

## Licence

Code: [MIT](LICENSE). The EEG data is not included and has its own terms.
