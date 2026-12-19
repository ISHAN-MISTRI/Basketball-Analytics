const sampleVersions={
  presentation:{label:'Client presentation · latest',file:'output/michael_presentation_sample.mp4',note:'Presentation layout: larger court maps, separate shot-location panel and three selected-player stat cards. The underlying v5 film, reviewed identities, coordinates and selected events are unchanged.'},
  jerseys:{label:'Previous layout · player names',file:'output/michael_jersey_names_sample.mp4',note:'Previous layout with ten distinct reviewed identities across both teams. Identity labels remain time-bounded; uncertain players keep T IDs.'},
  court:{label:'Earlier court calibration sample',file:'output/michael_refined_court_sample.mp4',note:'Earlier sample with seven reviewed names, stable wide-view court calibration and reviewed takeoff estimates.'},
  baseline:{label:'Original AI baseline · unreviewed',file:'output/baseline_preview.mp4',note:'Unreviewed AI baseline. Track IDs are not jerseys. No accepted shooting totals come from this clip.'}
};
const methodNote=' Names use jersey review, roster mapping and reference assistance. Court-plane positions are estimates. Shot rings are review tolerances of roughly 0.9–1.2 m, not measured confidence intervals. The map pauses during close-ups. Counters cover three selected events, not every shot in the clip.';
function setSampleVersion(key){const item=sampleVersions[key];$('video').src=item.file;$('videoStatus').textContent=item.note+methodNote;$('videoDownload').href=item.file;$('videoDownload').download=item.file.split('/').pop();$('video').poster=key==='presentation'?'output/presentation_v6/frame_700.jpg':'';}
for(const [key,item] of Object.entries(sampleVersions)){const option=document.createElement('option');option.value=key;option.textContent=item.label;$('version').append(option);}
$('version').onchange=e=>setSampleVersion(e.target.value);
$('present').onclick=()=>{const active=document.body.classList.toggle('presentation-mode');$('present').textContent=active?'Exit presentation':'Present';$('present').setAttribute('aria-pressed',String(active));};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&document.body.classList.contains('presentation-mode'))$('present').click();});
setSampleVersion('presentation');
