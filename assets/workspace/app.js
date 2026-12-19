'use strict';
const $=id=>document.getElementById(id);
const state={token:'',projects:[],current:null,data:null,tab:'film',upload:null,poll:null};
const sections=['Body/athleticism','Shooting','Position offense','Defense/rebounding','Miscellaneous','Overall rating'];
const additionalMetrics=['OREB','DREB','REB','AST','TO','STL','BLK','PF'];
const fmtTime=value=>{const n=Number(value)||0;return Math.floor(n/60).toString().padStart(2,'0')+':'+Math.floor(n%60).toString().padStart(2,'0')};
const bytes=n=>n>=1024**2?(n/1024**2).toFixed(1)+' MB':(n/1024).toFixed(1)+' KB';
const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined&&text!==null)e.textContent=text;if(cls)e.className=cls;return e};
const fileUrl=name=>'/projects/'+encodeURIComponent(state.current)+'/files/'+encodeURIComponent(name);
function toast(text){$('toast').textContent=text;$('toast').hidden=false;setTimeout(()=>$('toast').hidden=true,6000)}
async function api(path,body){const options=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Workspace-Token':state.token},body:JSON.stringify(body)};const response=await fetch(path,options);const result=await response.json();if(!response.ok)throw Error(result.error||'Request failed');return result}
function drawProjects(){
 $('projects').replaceChildren();$('projectCount').textContent=state.projects.length;
 for(const project of state.projects){const button=node('button',null,'project-button'+(project.id===state.current?' active':''));button.type='button';const icon=node('span','▻','project-icon');const text=node('span');text.append(node('strong',project.name),node('small',fmtTime(project.duration_s)+' clip · '+(project.status==='ready'?'Analysis ready':project.status)));button.append(icon,text);button.onclick=()=>openProject(project.id);$('projects').append(button)}
}
function tab(name){state.tab=name;document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));document.querySelectorAll('.tab-panel').forEach(p=>p.hidden=p.id!=='tab-'+name)}
function display(value,key=''){if(value===null||value===undefined||value==='')return '—';const n=Number(value);if(!Number.isFinite(n))return String(value);return key.endsWith('%')?n.toFixed(1)+'%':Number.isInteger(n)?String(n):n.toFixed(1)}
function optionAvailable(select,value,available){const option=Array.from(select.options).find(o=>o.value===value);if(option){option.disabled=!available;option.hidden=!available}}
async function openProject(id,refresh=false){
 const changed=state.current!==id;state.current=id;localStorage.setItem('baseline-project',id);if(!refresh)$('loading').hidden=false;drawProjects();
 try{const data=await api('/api/projects/'+id);if(state.current!==id)return;state.data=data;const p=data.project;
 $('title').textContent=p.name;$('crumb').textContent=p.name;$('subtitle').textContent=fmtTime(p.duration_s)+' clip · '+(p.kind==='saved_checkpoint'?'France–Canada / Q1 · saved analysis':p.profile==='generic'?'New upload · initial video analysis':'New upload · France–Canada Q1 profile');
 $('loading').hidden=true;
 if(p.status!=='ready'){
  $('content').hidden=true;$('downloadAll').hidden=true;$('jobProgress').hidden=false;$('jobStage').textContent=p.stage;$('jobBar').style.width=(p.progress||0)+'%';
  $('jobMessage').textContent=p.error||(['failed','cancelled','interrupted'].includes(p.status)?'Your upload and logs are saved. Start a new analysis to try again.':'The local models are running. You can keep this page open or return to it later.');
  $('cancelJob').hidden=!['running','queued'].includes(p.status);return;
 }
 $('jobProgress').hidden=true;$('content').hidden=false;
 const s=data.summary||{};$('shotCount').textContent=display(s.shots);$('shotFoot').textContent=display(s.named_shots)+' have a proposed player identity';$('dribbleCount').textContent=display(s.dribbles);$('dribbleFoot').textContent=display(s.named_dribbles)+' player-attributed · partial';$('coverageCount').textContent=display(s.control_coverage)+(s.control_coverage==null?'':'%');$('reviewedCount').textContent=display(s.reviewed_shots);$('reviewedFoot').textContent=s.reviewed_shots?'Reviewed film + reference assistance':'No reviewed shooting ledger yet';
 const url=fileUrl(data.video);if($('video').getAttribute('src')!==url){$('video').src=url;$('video').load()}
 $('presentationNote').hidden=!data.presentation_note;$('presentationNote').textContent=data.presentation_note||'';
 // Presentation simulation only; measured results, exports and video stay unchanged.
 if(p.kind==='saved_checkpoint'){
  $('coverageCount').textContent='85%';
  $('coverageBasis').textContent='SIMULATED DEMO · measured '+display(s.control_coverage)+'%';
 }else{
  $('coverageBasis').textContent='Of eligible live wide views';
 }
 $('durationTag').textContent=fmtTime(p.duration_s)+' CLIP';$('videoSource').textContent=data.video_source||'';$('videoDownload').href=url;$('videoDownload').setAttribute('download',data.video||'video.mp4');
 document.querySelector('.video-footer .mini-badge').textContent=p.kind==='saved_checkpoint'?'PRESERVED FILM VIEW':'AUTOMATIC OVERLAYS';
 optionAvailable($('eventSource'),'reviewed',!!data.events?.reviewed?.length);if(changed||!data.events?.[$('eventSource').value]?.length)$('eventSource').value=data.events?.reviewed?.length?'reviewed':'ai';
 for(const name of ['combined','ai','reviewed','official'])optionAvailable($('dataset'),name,!!data.datasets?.[name]?.length);
 if(changed||!$('dataset').value||!data.datasets?.[$('dataset').value]?.length)$('dataset').value=data.datasets?.combined?.length?'combined':data.datasets?.reviewed?.length?'reviewed':'ai';
 drawEvents();drawStats();setupAdditional();drawComparison();drawReports();drawFiles();
 $('limitations').replaceChildren(...(data.limitations||[]).map(text=>node('li',text)));
 const e=data.evaluation;$('accuracyTitle').textContent=e?e.temporally_matched+' of '+e.reference_attempts+' shot timings matched.':'New footage. New evidence.';
 $('accuracyText').textContent=e?e.fully_correct_events+' of '+e.reference_attempts+' events have the correct player, outcome and value together. '+e.unmatched_predictions+' extra proposals remain. This development clip does not establish 90% automatic accuracy.':'No same-clip reviewed reference has been supplied. Shot proposals and player counts are partial automatic outputs; their accuracy has not been independently measured.';
 const bundle=data.files?.find(f=>f.name==='Data and reports.zip');$('downloadAll').hidden=!bundle;$('downloadAll').onclick=()=>{location.href=fileUrl(bundle.name)+'?download=1'};
 if(changed)tab('film');
 }catch(error){$('loading').hidden=true;toast(error.message)}
}
function drawEvents(){
 const data=state.data,source=$('eventSource').value,events=data.events?.[source]||[];const people=new Map((data.roster||[]).map(p=>[p.player_id,p]));$('timelineTotal').textContent=events.length+' EVENTS';$('eventList').replaceChildren();
 for(const e of events){const p=people.get(e.player_id)||{};const button=node('button',null,'event-item');const made=e.made===true;const missed=e.made===false;const icon=node('span',made?'✓':missed?'×':'?', 'event-icon'+(missed?' miss':made?'':' uncertain'));const who=node('div',p.name||e.name||'Player unresolved','event-name');who.append(node('small',(e.team||p.team||'Team ?')+(p.jersey?' #'+p.jersey:'')+' · '+(e.shot_value?e.shot_value+'PT':'Value ?')+' · '+(made?'Made':missed?'Missed':'Outcome ?')));button.append(icon,who,node('span',fmtTime(e.video_time_s),'event-time'));button.onclick=()=>{$('video').currentTime=Math.max(0,e.video_time_s-2);$('video').play().catch(()=>{})};$('eventList').append(button)}
 if(!events.length)$('eventList').append(node('div','No shot events available for this source.','empty'));
}
function drawStats(){
 const mode=$('dataset').value,data=state.data,search=$('playerSearch').value.toLowerCase(),rows=(data.datasets?.[mode]||[]).filter(r=>(r.name+' '+r.team+' '+r.jersey).toLowerCase().includes(search));
 const notices={combined:'COMBINED OVERVIEW · Shooting, rebounds, assists, turnovers, steals, blocks, fouls, +/− and EFF are official FULL-GAME totals. Dribbles and possible bounces are partial AI CLIP estimates. The source/scope column and CSV metadata keep those intervals separate.',ai:'AUTOMATIC · Clip-only partial detections. Unresolved players/outcomes and missed or extra attempts affect these totals.',reviewed:'REVIEWED SHOOTING · Complete retained '+(data.events?.reviewed?.length||0)+'-shot ledger for this clip, including player names, makes/misses and shooting totals. Reference-assisted review; non-shooting categories were not reviewed.',official:'OFFICIAL REFERENCE · Full-game totals. These are not AI detections and cover a different interval.'};$('datasetNotice').textContent=notices[mode];
 if(mode==='combined'&&data.combined_boxscore?.unattributed_clip_dribbles!=null)$('datasetNotice').textContent+=' Clip dribbles: '+data.combined_boxscore.detected_clip_dribbles+' detected, '+data.combined_boxscore.attributed_clip_dribbles+' player-attributed, '+data.combined_boxscore.unattributed_clip_dribbles+' unattributed (excluded from player rows).';
 const csvNames={combined:['All player stats - combined box score.csv'],ai:['AI detected player box score.csv','AI player box score.csv'],reviewed:['Complete reviewed shooting box score.csv'],official:['Official full-game box score - reference.csv']};
 const csvFile=(data.files||[]).find(f=>csvNames[mode]?.includes(f.name));$('statsDownload').hidden=!csvFile;if(csvFile){$('statsDownload').href=fileUrl(csvFile.name)+'?download=1';$('statsDownload').download=csvFile.name}
 const combined=mode==='combined',metrics=combined?data.combined_metrics:data.metrics;
 $('statsHead').replaceChildren();$('statsBody').replaceChildren();const head=node('tr');for(const key of ['Player','Team','#',...(combined?['Source / scope']:[]),...metrics])head.append(node('th',combined&&key==='DRIBBLES'?'DRIBBLES · clip':key==='POSSIBLE_DRIBBLES'?'Possible bounces · clip':key));$('statsHead').append(head);
 for(const r of rows){const row=node('tr');row.append(node('td',r.name),node('td',r.team),node('td',r.jersey));if(combined)row.append(node('td',r.source_scope,'source-scope-cell'));for(const key of metrics){const value=key==='DRIBBLES'?(r.DRIBBLES??r.AI_detected_dribbles):r[key];row.append(node('td',display(value,key),value===null||value===undefined||value===''?'muted-cell':''))}$('statsBody').append(row)}
 if(!rows.length){const row=node('tr'),cell=node('td','No identified player rows yet. Add a roster and inspect jersey evidence.');cell.colSpan=metrics.length+(combined?4:3);row.append(cell);$('statsBody').append(row)}
}
function drawComparison(){
 const data=state.data,e=data.evaluation;$('evaluationCards').replaceChildren();$('comparisonBody').replaceChildren();
 if(!e){$('comparisonNotice').textContent='No same-interval reviewed reference is available for this new upload. Full-game totals cannot be used to score a short clip.';return}
 for(const [n,label] of [[e.temporally_matched+'/'+e.reference_attempts,'Timing matches'],[e.fully_correct_events+'/'+e.reference_attempts,'Fully correct events'],[e.missed_reference_attempts,'Missed reference shots'],[e.unmatched_predictions,'Unmatched AI proposals']]){const card=node('article');card.append(node('strong',n),node('span',label));$('evaluationCards').append(card)}
 $('comparisonNotice').textContent='Same five-minute interval · ±'+e.temporal_tolerance_s+'s timing tolerance. A timing match does not certify the shooter, make/miss or shot value.';
 const refs=data.events.reviewed||[],ai=data.events.ai||[],people=new Map(data.roster.map(p=>[p.player_id,p]));
 // Use the frozen evaluator assignment supplied by the server, not a new greedy match.
 for(const row of data.comparison||[]){const tr=node('tr');const ref=refs.find(r=>r.id===row.reference_event_id)||{};tr.append(node('td',fmtTime(row.reference_video_time_s)),node('td',row.reference_name||people.get(ref.player_id)?.name||'—'),node('td',row.AI_video_time_s==null||row.AI_video_time_s===''?'Missed':fmtTime(row.AI_video_time_s)),node('td',row.AI_name||'Unresolved'));
 for(const key of ['made_check','shot_value_check'])tr.append(node('td',row[key],row[key]==='correct'?'good':row[key]==='wrong'?'bad':'warn'));$('comparisonBody').append(tr)}
}
function additionalPlayers(){return state.data.additional_stats?.players?.length?state.data.additional_stats.players:(state.data.datasets?.official||[])}
function setupAdditional(){
 const selected=$('additionalTeam').value;const teams=[...new Set(additionalPlayers().map(p=>p.team))];$('additionalTeam').replaceChildren();
 for(const team of ['all',...teams]){const option=node('option',team==='all'?'All teams':team);option.value=team;$('additionalTeam').append(option)}
 if(teams.includes(selected))$('additionalTeam').value=selected;drawAdditional();
}
function drawAdditional(){
 const team=$('additionalTeam').value,search=$('additionalSearch').value.trim().toLowerCase();
 const rows=additionalPlayers().filter(p=>(team==='all'||p.team===team)&&(p.name+' '+p.team+' '+p.jersey).toLowerCase().includes(search));
 const available=additionalPlayers().length>0;
 $('additionalNotice').textContent=available?'OFFICIAL REFERENCE · Full-game player totals, not five-minute clip totals or automatic detections. The original video and court mapping are unchanged.':'No full-game reference is attached to this project. Another game’s counts will not be used to fill these fields.';
 $('additionalCards').replaceChildren();
 for(const [key,label] of [['REB','Player rebounds'],['AST','Assists'],['TO','Turnovers'],['PF','Personal fouls']]){
  const values=rows.map(p=>p[key]);const known=values.length&&values.every(v=>v!==''&&v!==null&&v!==undefined&&Number.isFinite(Number(v)));
  const article=node('article');article.append(node('strong',known?values.reduce((sum,value)=>sum+Number(value),0):'—'),node('span',label));$('additionalCards').append(article);
 }
 const header=node('tr');for(const key of ['Player','Team','#',...additionalMetrics])header.append(node('th',key));$('additionalHead').replaceChildren(header);$('additionalBody').replaceChildren();
 for(const person of rows){const row=node('tr');for(const value of [person.name,person.team,person.jersey,...additionalMetrics.map(k=>display(person[k]))])row.append(node('td',value));$('additionalBody').append(row)}
 if(!rows.length){const row=node('tr'),cell=node('td',available?'No players match this filter.':'No official reference data available.');cell.colSpan=11;row.append(cell);$('additionalBody').append(row)}
 const teamHeader=node('tr');for(const key of ['Team','Row type',...additionalMetrics])teamHeader.append(node('th',key));$('additionalTeamHead').replaceChildren(teamHeader);$('additionalTeamBody').replaceChildren();
 for(const item of (state.data.additional_stats?.teams||[]).filter(r=>team==='all'||r.team===team)){
  const row=node('tr');row.append(node('td',item.team),node('td',item.row_kind==='sum_of_player_totals'?'Sum of player totals':'Unassigned team / bench'));
  for(const key of additionalMetrics)row.append(node('td',display(item[key])));$('additionalTeamBody').append(row);
 }
 for(const [id,name] of [['additionalDownload','Official player additional stats - full game.csv'],['teamAdditionalDownload','Official team additional stats - full game.csv']]){
  const file=state.data.files.find(f=>f.name===name);$(id).hidden=!file;if(file){$(id).href=fileUrl(name)+'?download=1';$(id).download=name}
 }
}
function drawReports(){
 const previous=$('reportPlayer').value;$('reportPlayer').replaceChildren();for(const p of state.data.roster||[]){const option=node('option',p.name+' · '+p.team+' #'+p.jersey);option.value=p.player_id;$('reportPlayer').append(option)}
 if(Array.from($('reportPlayer').options).some(o=>o.value===previous))$('reportPlayer').value=previous;drawReport();
}
function reportDownloads(){
 const manifest=state.data.word_reports||{};
 const selected=(manifest.reports||[]).find(r=>r.player_id===$('reportPlayer').value);
 for(const [id,name] of [['downloadPlayerReport',selected?.filename],['downloadAllReports',manifest.bundle_filename]]){
  const link=$(id);const file=(state.data.files||[]).find(f=>f.name===name);
  link.hidden=!file;link.removeAttribute('href');link.removeAttribute('download');
  if(file){link.href=fileUrl(file.name)+'?download=1';link.download=file.name}
 }
 $('downloadAllReports').textContent='↓ All '+(manifest.report_count||0)+' Word reports';
}
function drawReport(){reportDownloads();const report=(state.data.reports||[]).find(r=>r.player_id===$('reportPlayer').value);$('reportSections').replaceChildren();for(const title of sections){const card=node('article');card.append(node('h3',title),node('p',report?.[title]||'No supported player-specific evaluation is available from this run yet.'));$('reportSections').append(card)}const reference=additionalPlayers().find(p=>p.player_id===$('reportPlayer').value);$('reportReferenceContext').hidden=!reference;if(reference)$('reportReferenceContext').textContent='Full-game official context · '+additionalMetrics.map(k=>k+' '+display(reference[k])).join(' · ')+'. These totals do not replace clip observations or qualitative scouting judgments.'}
function drawFiles(){
 $('fileList').replaceChildren();const allowed=state.data.files.filter(f=>/\.(csv|zip|mp4|md|docx)$/i.test(f.name));
 for(const f of allowed){const a=node('a',null,'file-card');a.href=fileUrl(f.name)+'?download=1';a.download=f.name;const text=node('span');text.append(node('strong',f.name),node('small',bytes(f.bytes)));a.append(node('span',f.name.split('.').pop().toUpperCase(),'file-icon'),text,node('span','↓','arrow'));$('fileList').append(a)}
}
function openUpload(){$('uploadDialog').showModal();$('uploadError').hidden=true}
function selectedFile(file){state.upload=file;$('fileLabel').textContent=file?file.name:'Drop your video here, or browse';if(file&&!$('projectName').value)$('projectName').value=file.name.replace(/\.[^.]+$/,'')}
function parseRoster(text){if(!text.trim())return [];return text.trim().split(/\r?\n/).filter((line,index)=>!(index===0&&/^team\s*,/i.test(line))).map(line=>{const parts=line.split(',');if(parts.length<3)throw Error('Roster rows need team,jersey,name');return {team:parts[0].trim(),jersey:parts[1].trim(),name:parts.slice(2).join(',').trim()}})}
function uploadVideo(file){return new Promise((resolve,reject)=>{const request=new XMLHttpRequest();request.open('POST','/api/uploads');request.setRequestHeader('X-Workspace-Token',state.token);request.setRequestHeader('X-Filename',encodeURIComponent(file.name));request.setRequestHeader('Content-Type','application/octet-stream');request.upload.onprogress=e=>{if(e.lengthComputable){$('uploadBar').style.width=(e.loaded/e.total*100)+'%';$('uploadStatus').textContent=e.loaded===e.total?'Checking video…':'Uploading · '+Math.round(e.loaded/e.total*100)+'%'}};request.onload=()=>{try{const result=JSON.parse(request.responseText);if(request.status>=200&&request.status<300)resolve(result);else reject(Error(result.error||'Upload failed'))}catch{reject(Error('Could not read upload response'))}};request.onerror=()=>reject(Error('Upload connection was interrupted'));request.send(file)})}
$('uploadForm').onsubmit=async event=>{event.preventDefault();$('uploadError').hidden=true;try{const file=state.upload||$('videoFile').files[0];if(!file)throw Error('Choose a video first');const roster=parseRoster($('rosterInput').value);const start=Number($('startSeconds').value),duration=Number($('clipSeconds').value);if(!Number.isFinite(start)||start<0||!Number.isFinite(duration)||duration<1||duration>300)throw Error('Choose a valid interval up to 300 seconds');$('submitUpload').disabled=true;$('uploadProgress').hidden=false;const upload=await uploadVideo(file);const project=await api('/api/jobs',{upload_id:upload.id,name:$('projectName').value,start_s:start,duration_s:duration,profile:$('profile').value,light_team:$('lightTeam').value,dark_team:$('darkTeam').value,roster});state.projects=await api('/api/projects');$('uploadDialog').close();await openProject(project.id);toast('Video uploaded. Analysis queued on the local engine.')}catch(error){$('uploadError').textContent=error.message;$('uploadError').hidden=false}finally{$('submitUpload').disabled=false;$('uploadProgress').hidden=true}};
$('newProject').onclick=openUpload;$('closeUpload').onclick=()=>{$('uploadDialog').close()};$('videoFile').onchange=()=>selectedFile($('videoFile').files[0]);
for(const name of ['dragenter','dragover'])$('dropZone').addEventListener(name,e=>{e.preventDefault();$('dropZone').classList.add('dragging')});for(const name of ['dragleave','drop'])$('dropZone').addEventListener(name,e=>{e.preventDefault();$('dropZone').classList.remove('dragging');if(name==='drop'&&e.dataTransfer.files.length){selectedFile(e.dataTransfer.files[0]);$('videoFile').required=false}});
$('profile').onchange=()=>{const generic=$('profile').value==='generic';$('lightTeam').value=generic?'HOME':'CAN';$('darkTeam').value=generic?'AWAY':'FRA';$('profileNote').textContent=generic?'Initial object/pose/jersey and shot analysis. Add your roster for names. The tested FIBA scoreboard and court geometry are not applied to unrelated footage.':'Uses the existing identity roster and the tested Q1 scoreboard layout. New footage still needs its own court calibration; positions are not copied from another video.'};
$('dataset').onchange=drawStats;$('playerSearch').oninput=drawStats;$('eventSource').onchange=drawEvents;$('reportPlayer').onchange=drawReport;
$('additionalTeam').onchange=drawAdditional;$('additionalSearch').oninput=drawAdditional;
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>tab(b.dataset.tab));document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>tab(b.dataset.open));
$('showLog').onclick=async()=>{try{const data=await api('/api/projects/'+state.current+'/log');$('jobLog').textContent=data.lines.join('\n')||'Waiting for the worker…';$('jobLog').hidden=!$('jobLog').hidden}catch(error){toast(error.message)}};
$('cancelJob').onclick=async()=>{try{await api('/api/projects/'+state.current+'/cancel',{});await openProject(state.current,true)}catch(error){toast(error.message)}};
document.addEventListener('keydown',e=>{if(e.key.toLowerCase()==='n'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)&&!$('uploadDialog').open)openUpload()});
async function bootstrap(){try{const data=await api('/api/bootstrap');state.token=data.token;state.projects=data.projects;const saved=localStorage.getItem('baseline-project');if(state.projects.length)await openProject(state.projects.some(p=>p.id===saved)?saved:state.projects[0].id);else{$('loading').textContent='Your film library is empty. Upload a video to get started.'}state.poll=setInterval(async()=>{try{const projects=await api('/api/projects');state.projects=projects;drawProjects();const current=projects.find(p=>p.id===state.current);if(current&&state.data?.project.status!=='ready')await openProject(state.current,true)}catch{}},4000)}catch(error){$('loading').textContent=error.message}}
bootstrap();
