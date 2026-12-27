# Rock Paper Scissors — Adaptive AI Arena

A responsive, browser-based Rock Paper Scissors game with an opponent that learns from the player's move sequences using an online n-gram prediction model.

## Features

- **Adaptive opponent:** predicts the player's next move using a variable-order Markov / n-gram model (1–4 move contexts).
- **Online learning:** updates transition counts after every round and adapts continuously.
- **Backoff and smoothing:** combines context lengths with Laplace smoothing to avoid brittle predictions.
- **Anti-predictability:** starts with randomized moves while data is limited.
- **Live model insights:** next-move forecast, confidence, number of learned moves, prediction accuracy, pattern count, and move distribution.
- **Local persistence:** learned patterns and best streak are stored in browser localStorage.
- **Privacy-first:** no account, external ML API, backend, or training-data upload.
- Responsive controls and accessible live round feedback.

## How the AI works

1. The model observes the player's move history.
2. It records which move followed each context of the previous 1, 2, 3, and 4 moves.
3. At the start of the next round, it scores likely moves using weighted context counts and Laplace smoothing.
4. When there is enough evidence, it predicts the most likely move and plays the counter. Otherwise it chooses randomly.
5. After the player moves, the model evaluates its previous forecast and updates its transition tables.

This is an interpretable, lightweight statistical machine-learning approach that runs entirely in the browser. It is not a neural network, and predictions are not guaranteed—random or non-repeating play can remain difficult to predict.

## Run locally

```bash
git clone https://github.com/harshit2k9/RockPaperScissors.git
cd RockPaperScissors
python -m http.server 8000
```

Open http://localhost:8000.

## GitHub Pages

The static site can be deployed directly from the repository root. In **Settings → Pages**, select **GitHub Actions** as the build and deployment source if using the included workflow.

## Files

- `index.html` — game and model-insights interface.
- `style.css` — responsive arena and AI dashboard.
- `script.js` — game logic, online learner, persistence, and metrics.
- `rock.png`, `paper.png`, `scissors.png` — move artwork.

## Privacy

Move history and best streak remain in this browser's localStorage. Use **Reset AI memory** to erase the model's learned data. Clearing browser site data also removes it.

## License

No license is declared.
