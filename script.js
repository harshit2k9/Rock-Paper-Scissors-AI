(() => {
  const MOVES = ['r', 'p', 's'];
  const WORDS = { r: 'Rock', p: 'Paper', s: 'Scissors' };
  const EMOJI = { r: '✊', p: '✋', s: '✌️' };
  const BEATS = { r: 's', p: 'r', s: 'p' };
  const STORAGE_KEY = 'rps-adaptive-ai-v2';
  const BEST_KEY = 'rps-best-streak';
  const INPUT_STEPS = 12, INPUT_SIZE = INPUT_STEPS * 3, HIDDEN_SIZE = 16;
  const $ = (id) => document.getElementById(id);

  let state = loadState();
  let userScore = 0, computerScore = 0, streak = 0, round = 0;
  let bestStreak = Number(localStorage.getItem(BEST_KEY) || 0);
  let pendingDecision = null;

  function emptyModel() {
    return { history: [], transitions: {}, totals: { r: 0, p: 0, s: 0 }, examples: [], nn: null,
      predictions: 0, correct: 0, aiRounds: 0, aiWins: 0, aiDraws: 0 };
  }
  function loadState() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (saved && Array.isArray(saved.history) && saved.totals) return { ...emptyModel(), ...saved };
      // Migrate move history from the earlier n-gram-only version and rebuild supervised examples.
      const previous = JSON.parse(localStorage.getItem('rps-adaptive-ai-v1'));
      if (previous && Array.isArray(previous.history) && previous.totals) {
        const migrated = { ...emptyModel(), history: previous.history.slice(-500),
          transitions: previous.transitions || {}, totals: previous.totals,
          predictions: previous.predictions || 0, correct: previous.correct || 0 };
        migrated.examples = migrated.history.map((move, index) => ({
          x: encode(migrated.history.slice(Math.max(0, index - INPUT_STEPS), index)), y: move
        })).slice(-300);
        try { localStorage.setItem(STORAGE_KEY, JSON.stringify(migrated)); } catch (_) {}
        return migrated;
      }
    } catch (_) {}
    return emptyModel();
  }
  function saveState() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (_) {}
  }
  function randomWeight() { return (Math.random() * 2 - 1) * 0.18; }
  function ensureNetwork() {
    if (state.nn) return;
    state.nn = {
      w1: Array.from({ length: HIDDEN_SIZE }, () => Array.from({ length: INPUT_SIZE }, randomWeight)),
      b1: Array(HIDDEN_SIZE).fill(0),
      w2: Array.from({ length: 3 }, () => Array.from({ length: HIDDEN_SIZE }, randomWeight)),
      b2: Array(3).fill(0)
    };
  }
  function encode(history) {
    const input = Array(INPUT_SIZE).fill(0);
    const recent = history.slice(-INPUT_STEPS);
    recent.forEach((move, i) => { input[i * 3 + MOVES.indexOf(move)] = 1; });
    return input;
  }
  function softmax(values) {
    const max = Math.max(...values);
    const exps = values.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / sum);
  }
  function networkPredict(history) {
    ensureNetwork();
    const x = encode(history), nn = state.nn;
    const hidden = nn.w1.map((weights, i) => Math.tanh(weights.reduce((sum, w, j) => sum + w * x[j], nn.b1[i])));
    const probs = softmax(nn.w2.map((weights, i) => weights.reduce((sum, w, j) => sum + w * hidden[j], nn.b2[i])));
    return Object.fromEntries(MOVES.map((move, i) => [move, probs[i]]));
  }
  function trainNetwork() {
    ensureNetwork();
    // Replay a small recent window so the network learns online without external libraries.
    const examples = state.examples.slice(-100), nn = state.nn, rate = 0.018;
    for (let epoch = 0; epoch < 3; epoch++) {
      for (const example of examples) {
        const x = example.x;
        const hidden = nn.w1.map((weights, i) => Math.tanh(weights.reduce((sum, w, j) => sum + w * x[j], nn.b1[i])));
        const output = softmax(nn.w2.map((weights, i) => weights.reduce((sum, w, j) => sum + w * hidden[j], nn.b2[i])));
        const target = MOVES.indexOf(example.y);
        const deltaOut = output.map((p, i) => p - (i === target ? 1 : 0));
        const deltaHidden = hidden.map((h, j) => (1 - h * h) * nn.w2.reduce((sum, row, i) => sum + row[j] * deltaOut[i], 0));
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < HIDDEN_SIZE; j++) nn.w2[i][j] -= rate * deltaOut[i] * hidden[j];
          nn.b2[i] -= rate * deltaOut[i];
        }
        for (let j = 0; j < HIDDEN_SIZE; j++) {
          for (let k = 0; k < INPUT_SIZE; k++) nn.w1[j][k] -= rate * deltaHidden[j] * x[k];
          nn.b1[j] -= rate * deltaHidden[j];
        }
      }
    }
  }

  function learn(move) {
    const history = state.history;
    const features = encode(history);
    state.examples.push({ x: features, y: move });
    if (state.examples.length > 300) state.examples.shift();
    for (let order = 1; order <= 4; order++) {
      if (history.length < order) continue;
      const context = history.slice(-order).join('');
      if (!state.transitions[order]) state.transitions[order] = {};
      if (!state.transitions[order][context]) state.transitions[order][context] = { r: 0, p: 0, s: 0 };
      state.transitions[order][context][move]++;
    }
    state.totals[move]++;
    history.push(move);
    if (history.length > 500) history.shift();
    trainNetwork();
    saveState();
  }

  function predictNext() {
    const history = state.history;
    const ngram = { r: 1, p: 1, s: 1 };
    let evidence = 0;
    for (let order = 1; order <= 4; order++) {
      if (history.length < order) continue;
      const counts = state.transitions[order]?.[history.slice(-order).join('')];
      if (!counts) continue;
      const total = MOVES.reduce((sum, move) => sum + counts[move], 0);
      const weight = order * order;
      for (const move of MOVES) ngram[move] += counts[move] * weight;
      evidence += total;
    }
    const ngramTotal = MOVES.reduce((sum, move) => sum + ngram[move], 0);
    const ngramP = Object.fromEntries(MOVES.map(move => [move, ngram[move] / ngramTotal]));
    const totalMoves = MOVES.reduce((sum, move) => sum + state.totals[move], 0);
    const frequencyP = Object.fromEntries(MOVES.map(move => [move, (state.totals[move] + 1) / (totalMoves + 3)]));
    const nnP = networkPredict(history);
    const nnWeight = Math.min(0.62, state.examples.length / 50 * 0.62);
    const ngramWeight = evidence ? 0.58 * (1 - nnWeight * 0.45) : 0.18;
    const frequencyWeight = Math.max(0.08, 1 - nnWeight - ngramWeight);
    const totalWeight = nnWeight + ngramWeight + frequencyWeight;
    const probabilities = Object.fromEntries(MOVES.map(move => [move,
      (nnP[move] * nnWeight + ngramP[move] * ngramWeight + frequencyP[move] * frequencyWeight) / totalWeight
    ]));
    return { probabilities, nnP, evidence };
  }

  function chooseWinningMove(probabilities) {
    // Expected payoff: +1 for an AI win, 0 for a draw, -1 for an AI loss.
    const payoffs = Object.fromEntries(MOVES.map(ai => [ai,
      MOVES.reduce((sum, user) => {
        if (user === ai) return sum;
        return sum + probabilities[user] * (BEATS[ai] === user ? 1 : -1);
      }, 0)
    ]));
    const ranked = [...MOVES].sort((a, b) => payoffs[b] - payoffs[a]);
    const edge = payoffs[ranked[0]] - payoffs[ranked[1]];
    // If there is no meaningful predictive edge, randomize instead of pretending certainty.
    const selected = edge < 0.035 ? MOVES[Math.floor(Math.random() * 3)] : ranked[0];
    return { move: selected, payoffs, edge, predicted: MOVES.slice().sort((a, b) => probabilities[b] - probabilities[a])[0], probabilities };
  }

  function renderAI() {
    const forecast = predictNext();
    const decision = chooseWinningMove(forecast.probabilities);
    const predicted = decision.predicted;
    $('moves-learned').textContent = state.history.length;
    $('accuracy').textContent = state.predictions ? Math.round(state.correct / state.predictions * 100) + '%' : '—';
    $('ai-win-rate').textContent = state.aiRounds ? Math.round(state.aiWins / state.aiRounds * 100) + '%' : '—';
    const patternCount = Object.values(state.transitions).reduce((sum, contexts) => sum + Object.keys(contexts).length, 0);
    $('patterns-count').textContent = patternCount;
    $('prediction').textContent = state.history.length ? WORDS[predicted] : 'Waiting for data';
    $('prediction-icon').textContent = state.history.length ? EMOJI[predicted] : '…';
    $('confidence').textContent = state.history.length ? Math.round(forecast.probabilities[predicted] * 100) + '% ensemble probability' : 'The model is untrained';
    $('ai-strategy').textContent = decision.edge < 0.035 ? 'Low confidence · randomized' : 'Counter: ' + WORDS[decision.move];
    const total = MOVES.reduce((sum, move) => sum + state.totals[move], 0);
    $('sample-count').textContent = total + (total === 1 ? ' sample' : ' samples');
    const names = { r: 'rock', p: 'paper', s: 'scissors' };
    for (const move of MOVES) {
      const pct = total ? Math.round(state.totals[move] / total * 100) : 0;
      $(names[move] + '-bar').style.width = pct + '%';
      $(names[move] + '-percent').textContent = pct + '%';
    }
    pendingDecision = decision;
  }

  function game(userMove) {
    if (pendingDecision?.predicted) {
      state.predictions++;
      if (pendingDecision.predicted === userMove) state.correct++;
    }
    const decision = pendingDecision || chooseWinningMove({ r: 1/3, p: 1/3, s: 1/3 });
    const aiMove = decision.move;
    const outcome = userMove === aiMove ? 'draw' : BEATS[aiMove] === userMove ? 'lose' : 'win';
    round++;
    $('round-number').textContent = round;
    document.querySelectorAll('.choice').forEach(el => el.classList.remove('green-glow', 'red-glow', 'gray-glow'));
    const chosen = $(userMove);
    state.aiRounds++;
    if (outcome === 'lose') {
      computerScore++; streak = 0; state.aiWins++;
      chosen.classList.add('red-glow');
      $('result-text').textContent = WORDS[aiMove] + ' beats ' + WORDS[userMove] + '. The AI takes this round!';
      $('action-message').textContent = decision.predicted === userMove ? 'Prediction correct — winning counter selected.' : 'The AI chose its best estimated counter. It will learn from this move.';
    } else if (outcome === 'win') {
      userScore++; streak++; bestStreak = Math.max(bestStreak, streak);
      localStorage.setItem(BEST_KEY, String(bestStreak));
      chosen.classList.add('green-glow');
      $('result-text').textContent = WORDS[userMove] + ' beats ' + WORDS[aiMove] + '. You win this round!';
      $('action-message').textContent = 'You beat the AI this time. Your move has been added to training.';
    } else {
      state.aiDraws++;
      chosen.classList.add('gray-glow');
      $('result-text').textContent = 'Both chose ' + WORDS[userMove] + '. It is a draw.';
      $('action-message').textContent = 'A tie. The model still learns from your choice.';
    }
    $('user-score').textContent = userScore;
    $('computer-score').textContent = computerScore;
    $('streak').textContent = streak;
    $('best-streak').textContent = bestStreak;
    learn(userMove);
    renderAI();
  }

  MOVES.forEach(move => $(move).addEventListener('click', () => game(move)));
  $('reset-game').addEventListener('click', () => {
    userScore = 0; computerScore = 0; streak = 0; round = 0;
    $('user-score').textContent = '0'; $('computer-score').textContent = '0';
    $('streak').textContent = '0'; $('round-number').textContent = '1';
    $('result-text').textContent = 'Match reset. The AI keeps its learned model.';
    $('action-message').textContent = 'Your move history remains available for learning.';
    document.querySelectorAll('.choice').forEach(el => el.classList.remove('green-glow', 'red-glow', 'gray-glow'));
  });
  $('reset-learning').addEventListener('click', () => {
    if (!window.confirm('Erase the AI neural network, learned patterns, and training history?')) return;
    state = emptyModel(); saveState(); renderAI();
    $('result-text').textContent = 'AI memory cleared. A fresh neural network is ready.';
    $('action-message').textContent = 'The opponent will start learning from your next move.';
  });
  $('best-streak').textContent = bestStreak;
  renderAI();
})();