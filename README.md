# Rock Paper Scissors — Adaptive AI Arena

A responsive, browser-based Rock Paper Scissors game with a locally trained neural predictor and an online, performance-weighted ensemble.

## Model architecture

The AI uses several independent experts rather than trusting one model:

- **Global frequency:** smoothed long-run move frequencies.
- **Recent frequency:** exponentially decayed recent behavior.
- **Variable-order Markov experts:** context lengths 1–5 with recency decay and Bayesian backoff.
- **Run-length expert:** looks for behavior associated with the current repeated-move streak.
- **Periodicity expert:** checks for repeated cycles at short lags.
- **Neural expert:** a compact online-trained multilayer perceptron, activated only after an initial history has accumulated.
- **Adaptive mixture:** expert weights are updated after each observed move using prequential log loss. Experts that predict better gain influence; weak experts lose influence.
- **Decision policy:** computes expected payoff for each move and uses a softmax policy to randomize when the estimated advantage is weak.

## Evaluation

- Predictions are evaluated prequentially: the forecast is made before the next user move is observed.
- Overall and last-50 prediction accuracy are tracked separately.
- Confidence calibration is summarized using confidence buckets and an approximate expected calibration error.
- AI win rate is measured independently from prediction accuracy.

## Limitations

There is no guaranteed winning strategy against genuinely random play. In that setting, no predictor can consistently do better than chance. The model is designed to identify stable, exploitable patterns, adapt when those patterns change, and avoid excessive confidence when evidence is weak. Metrics from a single browser session are not a controlled benchmark.

## Persistence and privacy

Model weights, expert scores, training examples, and move history are stored in this browser's localStorage. Nothing is sent to a server. **Reset AI memory** clears the locally stored model.

## Run locally

```bash
git clone https://github.com/harshit2k9/RockPaperScissors.git
cd RockPaperScissors
python -m http.server 8000
```

Open http://localhost:8000.

## GitHub Pages

The site is static and can be deployed from the repository root with the repository's GitHub Pages workflow.
