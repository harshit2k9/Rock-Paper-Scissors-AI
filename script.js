(() => {
  const MOVES = ['r', 'p', 's'];
  const WORDS = { r: 'Rock', p: 'Paper', s: 'Scissors' };
  const EMOJI = { r: '✊', p: '✋', s: '✌️' };
  const BEATS = { r: 's', p: 'r', s: 'p' };
  const STORAGE_KEY = 'rps-adaptive-ai-v1';
  const BEST_KEY = 'rps-best-streak';
  const $ = (id) => document.getElementById(id);

  let state = loadState();
  let userScore = 0, computerScore = 0, streak = 0, round = 0;
  let bestStreak = Number(localStorage.getItem(BEST_KEY) || 0);
  let pendingPrediction = null;

  function emptyModel() {
    return { history: [], transitions: {}, totals: { r: 0, p: 0, s: 0 }, predictions: 0, correct: 0 };
  }
  function loadState() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (saved && Array.isArray(saved.history) && saved.totals) return { ...emptyModel(), ...saved };
    } catch (_) {}
    return emptyModel();
  }
  function saveState() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (_) {}
  }
  function keyFor(sequence) { return sequence.join(''); }

  // Online n-gram learner: stores the move that followed each context of 1–4 moves.
  function learn(move) {
    const history = state.history;
    for (let order = 1; order <= 4; order++) {
      if (history.length < order) continue;
      const context = keyFor(history.slice(-order));
      if (!state.transitions[order]) state.transitions[order] = {};
      if (!state.transitions[order][context]) state.transitions[order][context] = { r: 0, p: 0, s: 0 };
      state.transitions[order][context][move]++;
    }
    state.totals[move]++;
    history.push(move);
    if (history.length > 500) history.shift();
    saveState();
  }

  function predictNext() {
    const history = state.history;
    const scores = { r: 1, p: 1, s: 1 }; // Laplace smoothing avoids zero-probability moves.
    let evidence = 0;
    // Longer matching contexts receive more weight; shorter contexts back off naturally.
    for (let order = 1; order <= 4; order++) {
      if (history.length < order) continue;
      const context = keyFor(history.slice(-order));
      const counts = state.transitions[order]?.[context];
      if (!counts) continue;
      const total = MOVES.reduce((sum, move) => sum + counts[move], 0);
      const weight = order * order;
      for (const move of MOVES) scores[move] += counts[move] * weight;
      evidence += total;
    }
    const totalScore = MOVES.reduce((sum, move) => sum + scores[move], 0);
    const probabilities = Object.fromEntries(MOVES.map(move => [move, scores[move] / totalScore]));
    const ranked = [...MOVES].sort((a, b) => probabilities[b] - probabilities[a]);
    // With little evidence, keep the opponent less exploitable by mixing in randomness.
    const confident = evidence >= 3 && probabilities[ranked[0]] - probabilities[ranked[1]] > 0.035;
    const predicted = confident ? ranked[0] : null;
    return { predicted, probabilities, confidence: predicted ? probabilities[predicted] : 1 / 3, evidence };
  }

  function renderAI() {
    const prediction = predictNext();
    $('moves-learned').textContent = state.history.length;
    $('accuracy').textContent = state.predictions ? Math.round(state.correct / state.predictions * 100) + '%' : '—';
    const patternCount = Object.values(state.transitions).reduce((sum, contexts) => sum + Object.keys(contexts).length, 0);
    $('patterns-count').textContent = patternCount;
    $('prediction').textContent = prediction.predicted ? WORDS[prediction.predicted] : 'Still learning';
    $('prediction-icon').textContent = prediction.predicted ? EMOJI[prediction.predicted] : '…';
    $('confidence').textContent = prediction.predicted ? Math.round(prediction.confidence * 100) + '% model confidence' : 'Gathering more patterns';
    const total = MOVES.reduce((sum, move) => sum + state.totals[move], 0);
    $('sample-count').textContent = total + (total === 1 ? ' sample' : ' samples');
    const names = { r: 'rock', p: 'paper', s: 'scissors' };
    for (const move of MOVES) {
      const pct = total ? Math.round(state.totals[move] / total * 100) : 0;
      $(names[move] + '-bar').style.width = pct + '%';
      $(names[move] + '-percent').textContent = pct + '%';
    }
    pendingPrediction = prediction;
  }

  function game(userMove) {
    // Score the previous round's forecast before training on the newly observed move.
    if (pendingPrediction?.predicted) {
      state.predictions++;
      if (pendingPrediction.predicted === userMove) state.correct++;
    }
    const forecast = pendingPrediction;
    const aiMove = forecast?.predicted ? BEATS[forecast.predicted] : MOVES[Math.floor(Math.random() * MOVES.length)];
    const outcome = userMove === aiMove ? 'draw' : BEATS[userMove] === aiMove ? 'win' : 'lose';
    round++;
    $('round-number').textContent = round;
    document.querySelectorAll('.choice').forEach(el => el.classList.remove('green-glow', 'red-glow', 'gray-glow'));
    const chosen = $(userMove);
    if (outcome === 'win') {
      userScore++; streak++; bestStreak = Math.max(bestStreak, streak);
      localStorage.setItem(BEST_KEY, String(bestStreak));
      chosen.classList.add('green-glow');
      $('result-text').textContent = WORDS[userMove] + ' beats ' + WORDS[aiMove] + '. You win this round!';
      $('action-message').textContent = 'Great read. The AI is updating its model.';
    } else if (outcome === 'lose') {
      computerScore++; streak = 0;
      chosen.classList.add('red-glow');
      $('result-text').textContent = WORDS[aiMove] + ' beats ' + WORDS[userMove] + '. The AI takes this round.';
      $('action-message').textContent = forecast?.predicted === userMove ? 'The prediction landed. The AI countered your move.' : 'The AI is learning from that move. Switch up your pattern!';
    } else {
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
    $('result-text').textContent = 'Match reset. Your AI training memory is intact.';
    $('action-message').textContent = 'Keep playing — the AI remembers your patterns.';
    document.querySelectorAll('.choice').forEach(el => el.classList.remove('green-glow', 'red-glow', 'gray-glow'));
  });
  $('reset-learning').addEventListener('click', () => {
    if (!window.confirm('Erase the AI\'s learned move history and prediction statistics?')) return;
    state = emptyModel(); saveState(); renderAI();
    $('result-text').textContent = 'AI memory cleared. A fresh learning session begins.';
    $('action-message').textContent = 'The opponent will start learning from your next move.';
  });

  $('best-streak').textContent = bestStreak;
  renderAI();
})();