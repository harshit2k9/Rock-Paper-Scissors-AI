let userScore=0,computerScore=0,streak=0,bestStreak=Number(localStorage.getItem('rps-best-streak')||0);document.getElementById('best-streak').textContent=bestStreak;
const userScoreEl=document.getElementById('user-score'),computerScoreEl=document.getElementById('computer-score');
const resultEl=document.querySelector('.result p'),messageEl=document.getElementById('action-message');
const choices=['r','p','s'];
const words={r:'Rock',p:'Paper',s:'Scissors'};
function game(userChoice){
 const computerChoice=choices[Math.floor(Math.random()*3)];
 const outcome=userChoice===computerChoice?'draw':({rs:'win',pr:'win',sp:'win'}[userChoice+computerChoice]||'lose');
 document.querySelectorAll('.choice').forEach(el=>el.classList.remove('green-glow','red-glow','gray-glow'));
 const chosen=document.getElementById(userChoice);
 if(outcome==='win'){userScore++;streak++;bestStreak=Math.max(bestStreak,streak);localStorage.setItem('rps-best-streak',String(bestStreak));document.getElementById('streak').textContent=streak;document.getElementById('best-streak').textContent=bestStreak;chosen.classList.add('green-glow');resultEl.textContent=words[userChoice]+' beats '+words[computerChoice]+'. You win this round!';messageEl.textContent='Nice move. Keep the momentum.'}
 else if(outcome==='lose'){computerScore++;streak=0;document.getElementById('streak').textContent=streak;chosen.classList.add('red-glow');resultEl.textContent=words[computerChoice]+' beats '+words[userChoice]+'. Computer takes this round.';messageEl.textContent='The next round is yours to take.'}
 else{chosen.classList.add('gray-glow');resultEl.textContent='Both chose '+words[userChoice]+'. It is a draw.';messageEl.textContent='Evenly matched. Try again.'}
 userScoreEl.textContent=userScore;computerScoreEl.textContent=computerScore;
}
choices.forEach(choice=>document.getElementById(choice).addEventListener('click',()=>game(choice)));
document.getElementById('reset-game').addEventListener('click',()=>{userScore=0;computerScore=0;streak=0;document.getElementById('streak').textContent='0';userScoreEl.textContent='0';computerScoreEl.textContent='0';resultEl.textContent='Score reset. Make your next move.';messageEl.textContent='A fresh match starts now.';document.querySelectorAll('.choice').forEach(el=>el.classList.remove('green-glow','red-glow','gray-glow'))});