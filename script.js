(() => {
  'use strict';
  const MOVES = ['r', 'p', 's'];
  const WORDS = { r: 'Rock', p: 'Paper', s: 'Scissors' };
  const EMOJI = { r: '✊', p: '✋', s: '✌️' };
  const BEATS = { r: 's', p: 'r', s: 'p' };
  const KEY = 'rps-adaptive-ai-v3';
  const OLD_KEYS = ['rps-adaptive-ai-v2', 'rps-adaptive-ai-v1'];
  const STEPS = 12, INPUTS = STEPS * 3, HIDDEN = 18;
  const EXPERTS = ['frequency', 'recent', 'markov1', 'markov2', 'markov3', 'markov4', 'markov5', 'repeat', 'periodic', 'neural'];
  const $ = id => document.getElementById(id);
  const uniform = () => ({ r: 1/3, p: 1/3, s: 1/3 });
  const fresh = () => ({
    version: 3, history: [], totals: { r: 0, p: 0, s: 0 }, examples: [], nn: null,
    expertWeights: Object.fromEntries(EXPERTS.map(k => [k, 1])),
    predictions: 0, correct: 0, aiRounds: 0, aiWins: 0, aiDraws: 0,
    recentResults: [], recentLosses: [], calibration: Array.from({length: 10}, () => ({n:0, confidence:0, correct:0}))
  });

  function load() {
    try {
      const current = JSON.parse(localStorage.getItem(KEY));
      if (current && current.version === 3 && Array.isArray(current.history)) return { ...fresh(), ...current };
      for (const key of OLD_KEYS) {
        const old = JSON.parse(localStorage.getItem(key));
        if (old && Array.isArray(old.history)) {
          const s = fresh();
          s.history = old.history.slice(-500).filter(m => MOVES.includes(m));
          s.totals = { r:0, p:0, s:0 };
          s.history.forEach(m => s.totals[m]++);
          s.examples = s.history.map((m,i) => ({x:encode(s.history.slice(Math.max(0,i-STEPS),i)), y:m})).slice(-300);
          return s;
        }
      }
    } catch (_) {}
    return fresh();
  }
  let state = load();
  let userScore=0, aiScore=0, streak=0, round=1;
  let bestStreak=Number(localStorage.getItem('rps-best-streak') || 0);
  let pending=null;

  function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (_) {} }
  function encode(history) {
    const x=Array(INPUTS).fill(0);
    history.slice(-STEPS).forEach((m,i)=>{ const k=MOVES.indexOf(m); if(k>=0)x[i*3+k]=1; });
    return x;
  }
  function normalize(counts, prior=uniform(), strength=5) {
    const total=MOVES.reduce((s,m)=>s+counts[m],0);
    const denom=total+strength;
    return Object.fromEntries(MOVES.map(m=>[m,(counts[m]+strength*prior[m])/denom]));
  }
  function softmax(a) {
    const mx=Math.max(...a), ex=a.map(v=>Math.exp(v-mx)), sum=ex.reduce((x,y)=>x+y,0);
    return ex.map(v=>v/sum);
  }
  function initNN() {
    if(state.nn)return;
    const rand=()=>((Math.random()*2)-1)*0.12;
    state.nn={w1:Array.from({length:HIDDEN},()=>Array.from({length:INPUTS},rand)),b1:Array(HIDDEN).fill(0),
      w2:Array.from({length:3},()=>Array.from({length:HIDDEN},rand)),b2:Array(3).fill(0)};
  }
  function nnForward(history) {
    initNN(); const x=encode(history), n=state.nn;
    const h=n.w1.map((row,i)=>Math.tanh(row.reduce((s,w,j)=>s+w*x[j],n.b1[i])));
    const p=softmax(n.w2.map((row,i)=>row.reduce((s,w,j)=>s+w*h[j],n.b2[i])));
    return Object.fromEntries(MOVES.map((m,i)=>[m,p[i]]));
  }
  function trainNN() {
    initNN(); const n=state.nn, examples=state.examples.slice(-90);
    if(examples.length<8)return;
    for(let epoch=0;epoch<2;epoch++) for(const ex of examples) {
      const x=ex.x, h=n.w1.map((row,i)=>Math.tanh(row.reduce((s,w,j)=>s+w*x[j],n.b1[i])));
      const p=softmax(n.w2.map((row,i)=>row.reduce((s,w,j)=>s+w*h[j],n.b2[i])));
      const y=MOVES.indexOf(ex.y), d=p.map((v,i)=>v-(i===y?1:0));
      const dh=h.map((v,j)=>(1-v*v)*n.w2.reduce((s,row,i)=>s+row[j]*d[i],0));
      const rate=0.012/Math.sqrt(1+examples.length/100);
      for(let i=0;i<3;i++){for(let j=0;j<HIDDEN;j++)n.w2[i][j]-=rate*d[i]*h[j];n.b2[i]-=rate*d[i];}
      for(let j=0;j<HIDDEN;j++){for(let k=0;k<INPUTS;k++)n.w1[j][k]-=rate*dh[j]*x[k];n.b1[j]-=rate*dh[j];}
    }
  }
  function countsForContext(order) {
    const h=state.history, context=h.slice(-order);
    const c={r:0,p:0,s:0}; let mass=0;
    for(let i=order;i<h.length;i++) {
      let match=true;
      for(let j=0;j<order;j++) if(h[i-order+j]!==context[j]) {match=false;break;}
      if(!match)continue;
      const age=h.length-i;
      const w=Math.pow(0.985,age);
      c[h[i]]+=w; mass+=w;
    }
    return {counts:c,mass};
  }
  function expertForecasts() {
    const h=state.history, total=h.length;
    const globalCounts={r:0,p:0,s:0}, recentCounts={r:0,p:0,s:0};
    h.forEach(m=>globalCounts[m]++);
    const recent=h.slice(-45); recent.forEach((m,i)=>recentCounts[m]+=Math.pow(0.965,recent.length-1-i));
    const prior=normalize(recentCounts,uniform(),3);
    const out={frequency:normalize(globalCounts,uniform(),6),recent:normalize(recentCounts,uniform(),5)};
    for(let order=1;order<=5;order++) {
      if(total<order+2){out['markov'+order]=prior;continue;}
      const {counts,mass}=countsForContext(order);
      out['markov'+order]=mass?normalize(counts,prior,Math.max(2.5,7-order)):prior;
    }
    // Run-length expert: estimate whether the current streak continues.
    if(total>=3) {
      let run=1; while(run<Math.min(12,total)&&h[total-1-run]===h[total-1])run++;
      const c={r:0,p:0,s:0}; let n=0;
      for(let i=1;i<h.length;i++) {
        let oldRun=1; while(oldRun<Math.min(12,i)&&h[i-1-oldRun]===h[i-1])oldRun++;
        if(oldRun===run){c[h[i]]++;n++;}
      }
      out.repeat=n>=2?normalize(c,prior,4):prior;
    } else out.repeat=prior;
    // Periodicity expert: compare the current suffix with earlier windows and learn
    // the move that followed each matching window (not merely the most repeated symbol).
    let best={score:0, p:prior};
    for(let period=2;period<=Math.min(12,Math.floor(total/2));period++) {
      const context=h.slice(total-period), c={r:0,p:0,s:0};
      let matches=0, weighted=0;
      for(let end=period;end<total;end++) {
        let same=true;
        for(let j=0;j<period;j++) if(h[end-period+j]!==context[j]) {same=false;break;}
        if(!same)continue;
        const age=total-end, w=Math.pow(0.985,age);
        c[h[end]]+=w; weighted+=w; matches++;
      }
      const score=weighted/(total-period+1);
      if(score>best.score && matches>=2) best={score,p:normalize(c,prior,4)};
    }
    out.periodic=best.score>0.08?best.p:prior;
    out.neural=total>=12 && state.examples.length>=12?nnForward(h):prior;
    return out;
  }
  function mixForecast(experts) {
    const weights=state.expertWeights;
    const sum=EXPERTS.reduce((s,k)=>s+Math.max(0.04,weights[k]||1),0);
    const p={r:0,p:0,s:0};
    for(const k of EXPERTS) {
      const w=Math.max(0.04,weights[k]||1)/sum;
      for(const m of MOVES)p[m]+=w*experts[k][m];
    }
    return p;
  }
  function updateExperts(pending, actual) {
    const eta=0.16;
    for(const k of EXPERTS) {
      const p=Math.max(0.025,pending.experts[k][actual]);
      state.expertWeights[k]=Math.max(0.04,Math.min(8,(state.expertWeights[k]||1)*Math.exp(-eta*(-Math.log(p)))));
    }
    // Prevent numerical collapse while preserving relative skill.
    const max=Math.max(...EXPERTS.map(k=>state.expertWeights[k]));
    if(max>0) for(const k of EXPERTS) state.expertWeights[k]/=max;
  }
  function decide(p) {
    const payoff={};
    for(const ai of MOVES) payoff[ai]=MOVES.reduce((s,user)=>{
      if(user===ai)return s;
      return s+p[user]*(BEATS[ai]===user?1:-1);
    },0);
    const sorted=[...MOVES].sort((a,b)=>payoff[b]-payoff[a]);
    const edge=payoff[sorted[0]]-payoff[sorted[1]];
    // Softmax over expected payoff keeps the policy randomized when the evidence is weak.
    const temperature=edge<0.07?0.24:0.09;
    const probs=softmax(MOVES.map(m=>payoff[m]/temperature));
    let r=Math.random(), move=sorted[0];
    for(let i=0;i<MOVES.length;i++){r-=probs[i];if(r<=0){move=MOVES[i];break;}}
    const predicted=[...MOVES].sort((a,b)=>p[b]-p[a])[0];
    return {move,predicted,p,edge,payoff};
  }
  function forecast() {
    const experts=expertForecasts(), p=mixForecast(experts), decision=decide(p);
    return {experts,p,decision};
  }
  function learn(actual) {
    if(pending && state.history.length>=3) {
      const pred=pending.decision.predicted, conf=pending.p[pred];
      state.predictions++; if(pred===actual)state.correct++;
      const bin=Math.min(9,Math.floor(conf*10));
      state.calibration[bin].n++; state.calibration[bin].confidence+=conf;
      if(pred===actual)state.calibration[bin].correct++;
      state.recentResults.push(pred===actual?1:0);
      if(state.recentResults.length>50)state.recentResults.shift();
      updateExperts(pending,actual);
    }
    const x=encode(state.history);
    state.examples.push({x,y:actual}); if(state.examples.length>400)state.examples.shift();
    state.totals[actual]++;
    state.history.push(actual); if(state.history.length>500)state.history.shift();
    trainNN(); save();
  }
  function render() {
    const f=forecast(), d=f.decision, p=f.p;
    $('moves-learned').textContent=state.history.length;
    $('accuracy').textContent=state.predictions?Math.round(state.correct/state.predictions*100)+'%':'—';
    $('ai-win-rate').textContent=state.aiRounds?Math.round(state.aiWins/state.aiRounds*100)+'%':'—';
    const patterns=Object.values(state.expertWeights).filter(w=>w>0.1).length;
    $('patterns-count').textContent=patterns+' experts';
    $('prediction').textContent=state.history.length?WORDS[d.predicted]:'Waiting for data';
    $('prediction-icon').textContent=state.history.length?EMOJI[d.predicted]:'…';
    $('confidence').textContent=state.history.length?Math.round(p[d.predicted]*100)+'% ensemble probability':'Collecting initial observations';
    $('ai-strategy').textContent=d.edge<0.07?'No strong edge · mixed strategy':'Counter: '+WORDS[d.move]+' · estimated edge '+Math.round(d.edge*100)+'%';
    const total=MOVES.reduce((s,m)=>s+state.totals[m],0);
    $('sample-count').textContent=total+' '+(total===1?'sample':'samples');
    const ids={r:'rock',p:'paper',s:'scissors'};
    for(const m of MOVES){const pct=total?Math.round(state.totals[m]/total*100):0;$(ids[m]+'-bar').style.width=pct+'%';$(ids[m]+'-percent').textContent=pct+'%';}
    const rolling=state.recentResults.length?Math.round(state.recentResults.reduce((a,b)=>a+b,0)/state.recentResults.length*100)+'%':'—';
    if($('rolling-accuracy'))$('rolling-accuracy').textContent=rolling;
    const calibrated=state.calibration.filter(b=>b.n>=5);
    const ece=calibrated.length?calibrated.reduce((s,b)=>s+b.n*Math.abs(b.correct/b.n-b.confidence/b.n),0)/calibrated.reduce((s,b)=>s+b.n,0):null;
    if($('calibration-error'))$('calibration-error').textContent=ece===null?'Warming up':Math.round(ece*100)+'%';
    if($('expert-leader')) {
      const leader=[...EXPERTS].sort((a,b)=>state.expertWeights[b]-state.expertWeights[a])[0];
      $('expert-leader').textContent=leader.replace('markov','Markov ');
    }
    pending={...f};
  }
  function play(user) {
    const decision=pending?.decision||decide(uniform());
    const ai=decision.move;
    state.aiRounds++;
    const userWon=user!==ai && BEATS[user]===ai;
    const aiWon=user!==ai && BEATS[ai]===user;
    if(aiWon){aiScore++;state.aiWins++;streak=0;$(user).classList.add('red-glow');$('result-text').textContent=WORDS[ai]+' beats '+WORDS[user]+'. AI wins this round.';$('action-message').textContent=decision.predicted===user?'Forecast correct; the counter was selected.':'The chosen move maximized estimated payoff.';}
    else if(userWon){userScore++;streak++;bestStreak=Math.max(bestStreak,streak);localStorage.setItem('rps-best-streak',String(bestStreak));$(user).classList.add('green-glow');$('result-text').textContent=WORDS[user]+' beats '+WORDS[ai]+'. You win this round!';$('action-message').textContent='Your move is now part of the training history.';}
    else {state.aiDraws++;$(user).classList.add('gray-glow');$('result-text').textContent='Both chose '+WORDS[user]+'. Draw.';$('action-message').textContent='The model learns from draws too.';}
    $('round-number').textContent=++round;$('user-score').textContent=userScore;$('computer-score').textContent=aiScore;
    $('streak').textContent=streak;$('best-streak').textContent=bestStreak;
    document.querySelectorAll('.choice').forEach(el=>el.classList.remove('green-glow','red-glow','gray-glow'));
    $(user).classList.add(aiWon?'red-glow':userWon?'green-glow':'gray-glow');
    learn(user); render();
  }
  MOVES.forEach(m=>$(m).addEventListener('click',()=>play(m)));
  $('reset-game').addEventListener('click',()=>{
    userScore=0;aiScore=0;streak=0;round=1;
    $('user-score').textContent='0';$('computer-score').textContent='0';$('streak').textContent='0';$('round-number').textContent='1';
    $('result-text').textContent='Match reset. The AI keeps its learned model.';$('action-message').textContent='Training history is preserved.';
    document.querySelectorAll('.choice').forEach(el=>el.classList.remove('green-glow','red-glow','gray-glow'));
  });
  $('reset-learning').addEventListener('click',()=>{
    if(!window.confirm('Erase the AI model, expert performance, and training history?'))return;
    state=fresh();pending=null;save();render();
    $('result-text').textContent='AI memory cleared. The model will learn from new rounds.';
    $('action-message').textContent='Initial observations will be collected before making confident predictions.';
  });
  $('best-streak').textContent=bestStreak;
  render();
})();