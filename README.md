# Rock Paper Scissors — Neural AI Arena

A responsive, browser-based Rock Paper Scissors game with an online-trained neural network and a decision layer that maximizes estimated expected payoff.

## AI architecture

- **Neural network:** a small 12-step one-hot input, 16-unit tanh hidden layer, and 3-class softmax output.
- **Online training:** each observed move becomes a supervised example; the network replays a rolling sample of recent examples after every round using backpropagation and gradient descent.
- **Ensemble prediction:** blends neural probabilities with variable-order n-gram transition counts and smoothed move frequencies.
- **Win-oriented decision layer:** evaluates each possible AI move against the predicted distribution and selects the move with the highest expected payoff (+1 win, 0 draw, -1 loss).
- **Uncertainty handling:** randomizes when the estimated advantage is too small instead of presenting a weak prediction as certainty.
- **Live metrics:** prediction accuracy and AI win rate are tracked separately.
- **Local-first:** weights, examples, and move history persist in localStorage. No backend, API key, or external ML service is needed.

## Important limitation

A neural network does not guarantee wins. Rock Paper Scissors has no universally winning move; against truly random play, no predictor can consistently gain an advantage. The model aims to exploit repeatable patterns while avoiding overconfidence. Its results depend on the amount and stability of observed behavior.

## Run locally

```bash
git clone https://github.com/harshit2k9/RockPaperScissors.git
cd RockPaperScissors
python -m http.server 8000
```

Open http://localhost:8000.

## GitHub Pages

This is a static site and can be deployed from the repository root using the included GitHub Actions Pages workflow.

## Privacy

Training examples, model weights, and best streak remain in this browser's localStorage. Use **Reset AI memory** to erase the neural network and training history.

## License

No license is declared.
