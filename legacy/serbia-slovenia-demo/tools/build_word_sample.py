"""Fill Michael's retained report patterns with reviewed sample evidence."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
import hashlib, json
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT.parent/'Jaylin Sellers - Windy City Bulls - 12062026.docx'
OUT=ROOT/'outputs/michael-meeting'
WORK=ROOT/'output/report_work'
OUT.mkdir(parents=True,exist_ok=True)
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W='{'+NS['w']+'}'
reference=json.loads((ROOT/'data/reference.json').read_text(encoding='utf-8'))
players={p['player_id']:p for p in reference['players']}
sample=json.loads((ROOT/'output/jersey_v5/meeting_sample.json').read_text())
with ZipFile(REF) as z: parts={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']); body=root.find('w:body',NS)
paras=body.findall('w:p',NS); section=deepcopy(body.find('w:sectPr',NS))
digest=hashlib.sha256(REF.read_bytes()).hexdigest()
(WORK/'artifact.md').write_text(f'''# Michael report template contract
Reference: {REF}
SHA256: {digest}
One portrait US Letter section. 1-inch margins. Reference has one page, rendered with Microsoft Word because bundled LibreOffice is absent. Render: reference/reference.pdf and page-1.png.
Title: centered bold underlined Rockwell 16 pt. Retain title, metadata paragraph properties, Rockwell metadata runs and inherited body typography. Six sections in order: BODY/ATHLETICISM, SHOOTING, POSITION OFFENSE, DEFENSE/REBOUNDING, MISCELLANEOUS, OVERALL RATING. No tables, images, fields, headers, footers or controls.
Slots: document.xml body p2:p7 are metadata; p9 is first section pattern; p10 is later-section pattern with a leading line break. Retain blank paragraphs p1 and p8. Rewrite all player-specific prose and metadata. Repeat report pattern with a page break before each next title. Three players, one page each intended. Pending judgments remain explicit. Date is preparation date, not unverified game date.
Preserve-only: every ZIP part except word/document.xml and word/_rels/document.xml.rels. Preserve sectPr exactly. Add only source-link relationships. All paragraph and run formatting derives from the retained components. Do not copy claims about Sellers to other players.
''',encoding='utf-8')

def fill(p,text):
    p=deepcopy(p); ts=p.findall('.//w:t',NS)
    for t in ts:t.text=''
    ts[0].text=text;ts[0].set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    return p

def block(title,text,first=False):
    p=deepcopy(paras[9] if first else paras[10]); ts=p.findall('.//w:t',NS)
    for t in ts:t.text=''
    ts[0].text=title+':'
    ts[1].text=text
    return p

content={
'SLO:22':{
'body':'Athletic grade pending. Has a follow-up finish in this segment, but there is not enough isolated film to assess strength, vertical pop or lateral quickness.',
'shooting':'Had 13 points on 4/9 from the field, 3/7 from 3 and 2/2 at the line in the official full-game box score. In the selected film, finished the second-chance layup at Q4 09:08 (demo 00:35). Only one reviewed attempt here, 1/1 for 2 points. Shooting mechanics and consistency pending.',
'offense':'Stayed involved after the initial miss and finished the next opportunity around the basket. The official event reference credits him with the offensive rebound at 09:09 and layup at 09:08. Useful second-chance scoring example. Ball-screen reads, passing vision and ability to create his own shot remain pending.',
'defense':'Had 5 rebounds, 3 steals and no blocks in the official full-game totals. Rebounds split 1 offensive and 4 defensive. The follow-up sequence gives us an offensive rebounding example. On-ball defense, help rotations and defensive rebounding habits are pending further film review.',
'misc':'Played 21:02 with 7 assists and no turnovers in the official box score. That is game-level production; the passing possessions have not been reviewed here. Background and season context pending.',
'overall':'Pending. Positive follow-up finish in the selected possession. Need a larger sample of his shooting, creation and defense before assigning a role, development recommendation or professional projection.'},
'SRB:7':{
'body':'Athletic grade pending. Gets to the basket on the reviewed drive. Need more possessions to assess first-step quickness, strength through contact and explosiveness.',
'shooting':'Finished with 5 points on 2/10 from the field and 1/4 from 3 in the official full-game box score. No free-throw attempts. Made the driving layup at Q4 09:36 (demo 00:08), his one reviewed attempt in this segment. Full-game shooting production was limited. Reasons for the misses and jump-shot mechanics remain pending.',
'offense':'Got to the basket off the drive and finished at 09:36. Serbia moved from 46 to 48 after the basket. Gives us a successful attacking possession, but not enough to establish a consistent creation role. Pick-and-roll decisions, passing and off-ball work pending.',
'defense':'Had 1 rebound, 1 steal and no blocks in the official full-game totals. The rebound was offensive. No defensive grade from this attacking sequence. Need film of his matchups, screen navigation, help positioning and rebounding effort.',
'misc':'Played 20:21 with no assists and 4 turnovers in the official box score. Those turnovers warrant film review before judging his ball security or decision-making. Background and season context pending.',
'overall':'Pending. The drive is a positive finishing example within a low-scoring game. Need to review the missed shots, turnovers and defensive possessions before making a development recommendation or professional projection.'},
'SLO:1':{
'body':'Athletic grade pending. The selected attempt does not give enough isolated film to assess strength, agility, length or vertical ability.',
'shooting':'Had 12 points on 3/6 from the field, 2/4 from 3 and 4/5 at the line in the official full-game box score. Missed the layup at Q4 09:12 (demo 00:32). His only selected reviewed attempt was 0/1 for 0 points. No reviewed three-point attempt in this segment. Mechanics and the reason for the miss remain pending.',
'offense':'Had an attempt around the basket at 09:12 but did not finish. Slovenia kept the possession alive, with Petkovski credited for the rebound and follow-up basket. Creation, passing reads and off-ball role pending further review.',
'defense':'Had 4 rebounds, 1 steal and no blocks in the official full-game totals. Rebounds split 1 offensive and 3 defensive. This shot sequence does not establish his defensive positioning, contest quality or rebounding habits. Defensive evaluation pending.',
'misc':'Played 22:44 with 2 assists and 3 turnovers in the official box score. The selected film does not show enough of those decisions to explain the numbers. Background and season context pending.',
'overall':'Pending. One missed layup is not enough to grade his finishing or shot selection. Need a wider mix of offensive and defensive possessions before assigning a role or professional projection.'}}

for child in list(body):body.remove(child)
rels=E.fromstring(parts['word/_rels/document.xml.rels'])
rel_ns='http://schemas.openxmlformats.org/package/2006/relationships'
for rid,url in [('sampleBoxScore','https://www.fiba.basketball/en/events/fiba-u20-eurobasket-2026/games/131751-SLO-SRB#boxscore'),('sampleFilm','https://www.youtube.com/watch?v=-HmkKIviuio')]:
    E.SubElement(rels,'{'+rel_ns+'}Relationship',Id=rid,Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',Target=url,TargetMode='External')

for index,pid in enumerate(['SLO:22','SRB:7','SLO:1']):
    p=players[pid]; c=content[pid]; ev=next(e for e in sample['events'] if e['player_id']==pid); totals=sample['sample_totals'][pid]
    title=deepcopy(paras[0])
    if index:
        pp=title.find('w:pPr',NS);E.SubElement(pp,W+'pageBreakBefore')
    body.extend([title,deepcopy(paras[1])])
    meta=[
        'DATE: 12/15/2026 (sample prepared; game date not confirmed)',
        'GAME: Slovenia vs Serbia, FIBA U20 EuroBasket 2026 Final',
        'SCOUT: AI-assisted draft for Michael Schneiderman; review pending',
        f'PLAYER/#: {p["name"]} #{p["jersey"]}',
        'SCHOOL/TEAM: '+('Slovenia' if p['team']=='SLO' else 'Serbia'),
        f'CLASS: N/A   HEIGHT: Pending   WEIGHT: Pending   POSITION: {p["position"]}']
    for pattern,text in zip(paras[2:8],meta):body.append(fill(pattern,text))
    body.append(deepcopy(paras[8]))
    scope=fill(paras[13],'SAMPLE SCOPE: 41 seconds of selected film. Full-game numbers are imported from FIBA. Selected events and identities use video review with official-reference assistance. Demo timestamps are approximate.')
    # The template's first body run supplies ordinary body type for this added scope line.
    for br in scope.findall('.//w:br',NS):br.getparent().remove(br)
    body.append(scope)
    for j,(heading,text) in enumerate([('BODY/ATHLETICISM',c['body']),('SHOOTING',c['shooting']),('POSITION OFFENSE',c['offense']),('DEFENSE/REBOUNDING',c['defense']),('MISCELLANEOUS',c['misc']),('OVERALL RATING',c['overall'])]):
        bp=block(heading,text,j==0)
        body.append(bp)
    source_note=fill(paras[13],'Sources: ')
    for br in source_note.findall('.//w:br',NS):br.getparent().remove(br)
    for k,(rid,label) in enumerate([('sampleBoxScore','FIBA box score / event reference'),('sampleFilm','source game video')]):
        if k:
            r=E.SubElement(source_note,W+'r');t=E.SubElement(r,W+'t');t.text='; ';t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        h=E.SubElement(source_note,W+'hyperlink');h.set('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id',rid)
        r=E.SubElement(h,W+'r');rp=E.SubElement(r,W+'rPr');E.SubElement(rp,W+'u').set(W+'val','single');E.SubElement(r,W+'t').text=label
    body.append(source_note)
body.append(section)
parts['word/document.xml']=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
parts['word/_rels/document.xml.rels']=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
dest=OUT/'Serbia Slovenia - Revised Scouting Reports.docx'
with ZipFile(dest,'w',ZIP_DEFLATED) as z:
    for n,b in parts.items():z.writestr(n,b)
with ZipFile(REF) as a,ZipFile(dest) as b:
    assert all(a.read(n)==b.read(n) for n in a.namelist() if n not in ['word/document.xml','word/_rels/document.xml.rels'])
assert hashlib.sha256(REF.read_bytes()).hexdigest()==digest
print(dest)
