const film=$('film');
const eventOffsets=[8,32,35];
for(const [i,event] of data.reviewed_events.entries()){
  const button=document.createElement('button');button.className='play-button';button.setAttribute('aria-label',`Review ${event.player_name}, Q${event.period} ${event.game_clock}, ${event.outcome}`);
  const number=document.createElement('span');number.className='play-number';number.textContent=String(i+1);
  const copy=document.createElement('span');copy.className='play-copy';const name=document.createElement('strong');name.textContent=event.player_name;const clock=document.createElement('small');clock.textContent=`${event.team} #${event.jersey} · Q${event.period} ${event.game_clock}`;copy.append(name,clock);
  const result=document.createElement('span');result.className='play-result'+(event.outcome==='missed'?' miss':'');result.textContent=event.outcome.toUpperCase();button.append(number,copy,result);
  button.onclick=()=>{const p=data.players.find(p=>p.player_id===event.player_id);if(p)choose(p);const video=$('video');const go=()=>{video.currentTime=Math.max(0,eventOffsets[i]-2);video.play().catch(()=>{});};if(!video.currentSrc.endsWith('michael_presentation_sample.mp4')){video.addEventListener('loadedmetadata',go,{once:true});$('version').value='presentation';setSampleVersion('presentation');}else go();};
  $('playChoices').append(button);
}
