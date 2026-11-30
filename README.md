# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/edisonradit93/makefun-vibration-20261130/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/edisonradit93/makefun-vibration-20261130/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Pure Python 3.13 standard-library solution for classifying vibration amplitude time series (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) and estimating departure onset time.

## Architecture

- `main.py`: CLI entrypoint reading `*.in` JSON files from `MAKEFUN_INPUT_DIR` (default `/input`) and writing `<stem>.out` JSON files to `MAKEFUN_OUTPUT_DIR` (default `/output`).
- `classifier.py`: Deterministic, O(N log N) pure-stdlib pipeline covering inactive low-floor filtering, isolated glitch removal, restart transient suppression, Rule A/B/C `insufficient_data` checks, and log-scale change-point & trend-shape classification.
