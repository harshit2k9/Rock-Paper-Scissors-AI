# Rock Paper Scissors — Adaptive AI Arena

A responsive browser-based Rock Paper Scissors game featuring an online-adaptive ensemble of statistical and neural predictors.

## Model architecture

The predictor combines several experts:

- **Global frequency:** smoothed long-run move frequencies.
- **Recent frequency:** exponentially decayed recent behavior.
- **Variable-order Markov experts:** context lengths 1–5 with recency decay and Bayesian backoff.
- **Run-length and periodicity experts:** signals based on repeated moves and short cycles.
- **Neural expert:** a compact online-trained multilayer perceptron activated after sufficient history.
- **Adaptive mixture:** expert weights are updated using prequential log loss.
- **Decision policy:** expected payoff and softmax sampling avoid overconfidence when estimated advantages are weak.

## Evaluation

- Predictions are evaluated before the next user move is observed.
- Overall and recent prediction accuracy are tracked separately.
- Confidence calibration is summarized using confidence buckets and approximate expected calibration error.
- AI win rate is measured separately from prediction accuracy.

## Limitations

There is no guaranteed winning strategy against genuinely random play. A predictor cannot consistently outperform chance when moves are independent and random. Metrics from an individual browser session are not a controlled benchmark.

## Persistence and privacy

Model weights, expert scores, training examples and move history are stored in the current browser's localStorage. Nothing is sent to a server. **Reset AI memory** clears the locally stored model.

## Run locally

```bash
git clone https://github.com/harshit2k9/Rock-Paper-Scissors-AI.git
cd Rock-Paper-Scissors-AI
python -m http.server 8000
```

Open http://localhost:8000.

## Deployment

The repository includes a GitHub Pages workflow for deploying the static site from the repository root.
