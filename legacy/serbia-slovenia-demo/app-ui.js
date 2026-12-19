const data=window.REFERENCE;
let selected=null;
const notes={};
const $=id=>document.getElementById(id);
const roster=$('roster');
const supportedIdentities=new Set(['SLO:1','SLO:5','SLO:6','SLO:14','SLO:22','SRB:3','SRB:7','SRB:8','SRB:22','SRB:88']);
function choose(p){
  if(selected)notes[selected.player_id]=$('notes').value;
  selected=p;$('playerName').textContent=p.name;
  $('playerMeta').textContent=`${p.team} · #${p.jersey} · ${p.position} · ${p.minutes} MIN`;
  $('metrics').replaceChildren();
  for(const [label,value] of [['Points',p.points],['Field goals',p.fg],['Three-pointers',p.three_pt],['Free throws',p.ft],['Rebounds',p.reb],['Assists',p.ast],['Turnovers',p.to],['Steals / blocks',`${p.stl} / ${p.blk}`]]){
    const card=document.createElement('div');card.className='metric';const small=document.createElement('small');small.textContent=label;const strong=document.createElement('strong');strong.textContent=value;card.append(small,strong);$('metrics').append(card);
  }
  $('context').textContent=(supportedIdentities.has(p.player_id)?'Appears in reviewed identity intervals in the sample. ':'Identity is not reviewed in this sample. ')+'Numbers above are official full-game totals, not AI measurements.';
  $('notes').value=notes[p.player_id]||'';
  for(const row of roster.querySelectorAll('tr')){const active=row.dataset.id===p.player_id;row.classList.toggle('is-selected',active);row.setAttribute('aria-selected',String(active));}
}
function render(){
  roster.replaceChildren();const q=$('search').value.toLowerCase();
  for(const p of data.players.filter(p=>($('team').value==='ALL'||p.team===$('team').value)&&(`${p.name} ${p.jersey}`.toLowerCase().includes(q)))){
    const row=document.createElement('tr');row.dataset.id=p.player_id;row.tabIndex=0;row.setAttribute('aria-label',`Review ${p.name}, ${p.team} number ${p.jersey}`);
    for(const [i,value] of [`${p.team} #${p.jersey}`,p.name,p.points,p.fg,p.three_pt,p.reb,p.ast].entries()){
      const cell=document.createElement('td');cell.textContent=value;if(i===0)cell.className='team-cell'+(p.team==='SRB'?' serbia':'');row.append(cell);
    }
    row.onclick=()=>choose(p);row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(p);}};row.classList.toggle('is-selected',selected?.player_id===p.player_id);row.setAttribute('aria-selected',String(selected?.player_id===p.player_id));roster.append(row);
  }
}
$('team').onchange=render;$('search').oninput=render;
let videoURL=null;
$('videoFile').onchange=e=>{if(videoURL)URL.revokeObjectURL(videoURL);const file=e.target.files[0];if(!file)return;videoURL=URL.createObjectURL(file);$('video').src=videoURL;$('videoStatus').textContent=`Local footage: ${file.name}. No new analysis is applied in the browser.`;};
$('export').onclick=()=>{if(selected)notes[selected.player_id]=$('notes').value;const blob=new Blob([JSON.stringify({source:'scout_entered_notes',notes},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='scout-review-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
render();choose(data.players.find(p=>p.player_id==='SLO:22')||data.players[0]);
