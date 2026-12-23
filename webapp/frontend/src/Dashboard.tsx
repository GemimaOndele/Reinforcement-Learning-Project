import React,{useEffect,useMemo,useState} from 'react';
import './Dashboard.css';

type Prediction={label:string;confidence:number;probabilities:Record<string,number>};
type DashboardRecord={result:{baseline:Prediction;focused:Prediction|null;baseline_ms:number;focused_ms?:number;steps:number;stop_reason?:string|null;final_window?:number[];trajectory:{step:number;action:string;window_xyxy:number[];score:number|null}[]};width:number;height:number;reasons:string[];persisted?:boolean};
type ScienceRow={condition:string;method:string;accuracy:number;macro_f1:number;latency_ms:number;mcnemar_p?:number|null};
type ScienceRun={seed:string;rows:ScienceRow[]};
type DashboardProps={history:DashboardRecord[];mode:string;storage:string;onNavigate?:(page:string)=>void;compact?:boolean};
type Card={label:string;value:string|number;detail:string;tone?:'caution'|'focus'};

const sceneNames:Record<string,string>={buildings:'Architecture urbaine',forest:'Forêt',glacier:'Glacier',mountain:'Montagne',sea:'Littoral',street:'Rue urbaine'};
const methodNames:Record<string,string>={full_image:'CNN · image entière',center_crop:'Recadrage central',random_crop:'Recadrage aléatoire',reinforce:'REINFORCE',max_confidence_grid:'Grille · confiance max.',oracle_grid:'Oracle (non déployable)'};
const methodOrder=Object.keys(methodNames);
const actionNames:Record<string,string>={up:'Haut',down:'Bas',left:'Gauche',right:'Droite',shrink:'Zoom / réduction',stop:'Arrêt'};
const modeNames:Record<string,string>={loading:'Connexion en cours',offline:'API inaccessible',absent:'Modèles absents',cnn:'CNN disponible',full:'CNN + REINFORCE disponibles'};
const isFiniteNumber=(n:unknown):n is number=>typeof n==='number'&&Number.isFinite(n);
const numbers=(values:unknown[])=>values.filter(isFiniteNumber);
const mean=(a:number[])=>a.length?a.reduce((s,n)=>s+n,0)/a.length:null;
const quantile=(a:number[],p:number)=>{if(!a.length)return null;const sorted=[...a].sort((a,b)=>a-b);return sorted[Math.max(0,Math.ceil(p*sorted.length)-1)]};
const ratio=(n:number,d:number)=>d?n/d:null;
const fmt=(n:number|null,digits=1,suffix='')=>n===null?'—':n.toLocaleString('fr-FR',{minimumFractionDigits:digits,maximumFractionDigits:digits})+suffix;
const pct=(n:number|null,digits=1)=>n===null?'—':fmt(n*100,digits,' %');
const delta=(n:number|null)=>n===null?'—':(n>0?'+':'')+fmt(n*100,2,' pts');
const validBox=(a:DashboardRecord)=>{const box=a.result.final_window;return box&&box.length===4&&box.every(isFiniteNumber)&&a.width>0&&a.height>0&&box[0]>=0&&box[1]>=0&&box[2]<=a.width&&box[3]<=a.height&&box[2]>box[0]&&box[3]>box[1]?box:null};
const regionFraction=(a:DashboardRecord)=>{const b=validBox(a);return b?(b[2]-b[0])*(b[3]-b[1])/(a.width*a.height):null};

function summarize(history:DashboardRecord[]){
 const paired=history.filter(a=>!!a.result.focused);
 const alerts=history.filter(a=>a.reasons.length>0);
 const disagreements=paired.filter(a=>a.result.baseline.label!==a.result.focused?.label);
 const roiFractions=numbers(paired.map(regionFraction));
 return {paired,alerts,disagreements,roiFractions,
  agreement:ratio(paired.length-disagreements.length,paired.length),
  reviewRate:ratio(alerts.length,history.length),
  cnnConfidence:mean(numbers(history.map(a=>a.result.baseline.confidence))),
  rlConfidence:mean(numbers(paired.map(a=>a.result.focused?.confidence))),
  confidenceDelta:mean(numbers(paired.map(a=>(a.result.focused?.confidence??NaN)-a.result.baseline.confidence))),
  cnnLatency:mean(numbers(history.map(a=>a.result.baseline_ms))),
  cnnP95:quantile(numbers(history.map(a=>a.result.baseline_ms)),.95),
  rlLatency:mean(numbers(paired.map(a=>a.result.focused_ms))),
  rlP95:quantile(numbers(paired.map(a=>a.result.focused_ms)),.95),
  totalActions:paired.reduce((s,a)=>s+(isFiniteNumber(a.result.steps)?a.result.steps:0),0),
  meanActions:mean(numbers(paired.map(a=>a.result.steps))),
  roiShare:mean(roiFractions),
  reducedROI:ratio(roiFractions.filter(f=>f<1).length,roiFractions.length)};
}

function compareScience(runs:ScienceRun[],condition:string){
 const grouped:Record<string,ScienceRow[]>={};
 for(const run of runs){
  const found=new Set<string>();
  for(const row of run.rows){
   if(row.condition!==condition||found.has(row.method)||![row.accuracy,row.macro_f1,row.latency_ms].every(isFiniteNumber))continue;
   found.add(row.method);(grouped[row.method]??=[]).push(row);
  }
 }
 return [...Object.keys(grouped)].sort((a,b)=>{const ai=methodOrder.indexOf(a),bi=methodOrder.indexOf(b);return(ai<0?99:ai)-(bi<0?99:bi)||a.localeCompare(b)}).map(method=>{
  const rows=grouped[method];return {method,n:rows.length,accuracy:mean(rows.map(r=>r.accuracy)),f1:mean(rows.map(r=>r.macro_f1)),latency:mean(rows.map(r=>r.latency_ms))};
 });
}

function pairedScienceGap(runs:ScienceRun[],condition:string){
 const deltaValues:number[]=[],pValues:number[]=[],rlSignatures=new Set<string>();
 for(const run of runs){
  const cnn=run.rows.find(r=>r.condition===condition&&r.method==='full_image');
  const rl=run.rows.find(r=>r.condition===condition&&r.method==='reinforce');
  if(cnn&&rl&&isFiniteNumber(cnn.accuracy)&&isFiniteNumber(rl.accuracy))deltaValues.push(rl.accuracy-cnn.accuracy);
  if(rl&&isFiniteNumber(rl.mcnemar_p))pValues.push(rl.mcnemar_p);
 }
 // Same accuracy and F1 for every policy seed on every condition means the
 // policies behave identically: a zero spread is then not evidence of stability.
 for(const run of runs)rlSignatures.add(JSON.stringify(run.rows.filter(r=>r.method==='reinforce').map(r=>[r.condition,r.accuracy,r.macro_f1]).sort()));
 const maxP=pValues.length?Math.max(...pValues):null;
 return {gap:mean(deltaValues),n:deltaValues.length,maxP,pComplete:pValues.length===deltaValues.length&&pValues.length>0,identicalPolicies:runs.length>1&&rlSignatures.size===1};
}

function gapDetail(g:ReturnType<typeof pairedScienceGap>){
 const parts=[`RL − CNN sur ${g.n} seed(s) appariée(s)`];
 if(g.pComplete&&g.maxP!==null)parts.push(g.maxP<0.05?`McNemar p < 0,05 pour chaque seed`:`non significatif (McNemar p max = ${g.maxP.toFixed(3).replace('.',',')})`);
 else parts.push('significativité non disponible : voir le rapport R4');
 if(g.identicalPolicies)parts.push('politiques identiques sur les seeds : dispersion non mesurable');
 return parts.join(' · ');
}

function csvLink(rows:(string|number|boolean|null|undefined)[][]){
 const cell=(value:string|number|boolean|null|undefined)=>{
  const raw=value==null?'':String(value);
  // Prevent text from being interpreted as a spreadsheet formula on CSV import.
  const text=typeof value==='string'&&/^[=+@\-]/.test(raw)?"'"+raw:raw;
  return '"'+text.replace(/"/g,'""')+'"';
 };
 return 'data:text/csv;charset=utf-8,'+encodeURIComponent(rows.map(row=>row.map(cell).join(',')).join('\r\n'));
}

function Metric({label,value,detail,tone}:Card){
 return <article className={'dash-metric'+(tone?' dash-metric-'+tone:'')}><small>{label}</small><strong>{value}</strong><span>{detail}</span></article>;
}

function Bar({label,value,max,display,tone='cyan'}:{label:string;value:number;max:number;display:string;tone?:string}){
 const width=Math.min(100,Math.max(0,max>0?value/max*100:0));
 return <div className="dash-bar-row"><span>{label}</span><div className="dash-track" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={Math.max(1,max)} aria-valuenow={Math.max(0,Math.min(Math.max(1,max),value))} aria-valuetext={display}><i className={'dash-fill dash-'+tone} style={{width:width+'%'}}/></div><b>{display}</b></div>;
}

export default function Dashboard({history,mode,storage,onNavigate,compact=false}:DashboardProps){
 const [runs,setRuns]=useState<ScienceRun[]>([]),[scienceStatus,setScienceStatus]=useState('Chargement des évaluations…'),[condition,setCondition]=useState('clean');
 useEffect(()=>{const controller=new AbortController();fetch('/api/science',{signal:controller.signal,cache:'no-store'}).then(r=>{if(!r.ok)throw Error();return r.json()}).then(data=>{const found:ScienceRun[]=Array.isArray(data.runs)?data.runs.filter((r:ScienceRun)=>Array.isArray(r.rows)):[];setRuns(found);const choices=[...new Set(found.flatMap(r=>r.rows.map(row=>row.condition)))];setCondition(choices.includes('clean')?'clean':choices[0]??'clean');setScienceStatus(data.provenance_consistent===false?'Artefacts R4 incohérents : CNN/manifeste différents ou seed dupliquée. Les métriques sont masquées.':found.length?(data.complete?'':`Résultats partiels : ${found.length}/3 seeds R4 disponibles. Les moyennes affichées sont provisoires et ne constituent pas une synthèse multi-seeds.`):'Aucun artefact R4 disponible.')}).catch(()=>{if(!controller.signal.aborted)setScienceStatus('Évaluations R4 indisponibles.')});return()=>controller.abort()},[]);
 const s=useMemo(()=>summarize(history),[history]);
 const distribution=Object.entries(sceneNames).map(([id,label])=>({label,count:history.filter(a=>(a.result.focused??a.result.baseline).label===id).length}));
 const actions=Object.entries(actionNames).map(([action,label])=>({label,count:s.paired.reduce((n,a)=>n+a.result.trajectory.filter(f=>f.action.toLowerCase()===action&&f.step>0).length,0)}));
 const maxActions=Math.max(1,...actions.map(a=>a.count));
 const conditions=[...new Set(runs.flatMap(r=>r.rows.map(x=>x.condition)))];
 const scienceRows=compareScience(runs,condition),scienceCNN=scienceRows.find(r=>r.method==='full_image'),scienceRL=scienceRows.find(r=>r.method==='reinforce'),scienceGap=pairedScienceGap(runs,condition);
 const recent=history.slice(0,8).reverse();
 const sessionExport=csvLink([['analysis_index','cnn_label','rl_label','cnn_confidence','rl_confidence','cnn_ms','rl_ms','rl_actions','review_flag','roi_fraction'],...[...history].reverse().map((a,i)=>[i+1,a.result.baseline.label,a.result.focused?.label,a.result.baseline.confidence,a.result.focused?.confidence,a.result.baseline_ms,a.result.focused_ms,a.result.steps,a.reasons.length>0,regionFraction(a)])]);
 const scienceExport=csvLink([['seed','condition','method','accuracy','macro_f1','mean_latency_ms'],...runs.flatMap(run=>run.rows.map(row=>[run.seed,row.condition,row.method,row.accuracy,row.macro_f1,row.latency_ms]))]);
 const sessionCards:Card[]=[
  {label:'Analyses terminées',value:history.length,detail:'Images, essais et trames analysés'},
  {label:'Comparaisons REINFORCE',value:s.paired.length,detail:history.length?pct(ratio(s.paired.length,history.length))+' des analyses':'En attente de résultats',tone:'focus'},
  {label:'Revue humaine',value:s.alerts.length,detail:history.length?pct(s.reviewRate)+' des analyses signalées':'Aucun résultat',tone:s.alerts.length?'caution':undefined},
  {label:'Accord CNN / RL',value:pct(s.agreement),detail:s.paired.length?`${s.paired.length-s.disagreements.length} / ${s.paired.length} résultats comparés`:'Aucune paire',tone:'focus'},
  {label:'Confiance CNN',value:pct(s.cnnConfidence),detail:'Moyenne des sorties du CNN'},
  {label:'Confiance REINFORCE',value:pct(s.rlConfidence),detail:'Moyenne des sorties RL',tone:'focus'},
  {label:'Écart de confiance',value:delta(s.confidenceDelta),detail:'RL − CNN, sur les mêmes analyses'},
  {label:'Région finale moyenne',value:pct(s.roiShare),detail:s.roiFractions.length?`${s.roiFractions.length} fenêtres valides`:'Aucune fenêtre mesurée'},
  {label:'Régions réduites',value:pct(s.reducedROI),detail:'Part des fenêtres < taille de l’image'},
  {label:'Latence CNN moyenne',value:fmt(s.cnnLatency,1,' ms'),detail:'P95 : '+fmt(s.cnnP95,1,' ms')},
  {label:'Latence RL moyenne',value:fmt(s.rlLatency,1,' ms'),detail:'P95 : '+fmt(s.rlP95,1,' ms')},
  {label:'Actions REINFORCE',value:s.totalActions,detail:'Moyenne : '+fmt(s.meanActions,1,' / essai')}
 ];
 return <div className={'dash-root'+(compact?' dash-compact':'')} aria-label="Tableau de bord SceneFocus" data-testid="dashboard-enhanced">
  <section className="dash-overview"><div><h2>Supervision des analyses</h2><p>Indicateurs calculés à partir de l’historique chargé.</p></div><div className="dash-service"><span className={'dash-status'+(['full','cnn'].includes(mode)?' dash-status-on':'')}>{modeNames[mode]??mode}</span><span>{storage==='postgresql'?'Stockage PostgreSQL configuré':'Historique local'}</span></div></section>
  <div className="dash-section-head"><h2>Activité de la session</h2><div className="dash-actions">{history.length>0&&<a download="scenefocus-session-kpi.csv" href={sessionExport}>Exporter CSV</a>}{onNavigate&&<><button onClick={()=>onNavigate('Simulation')}>Simulation</button><button onClick={()=>onNavigate('Analyse')}>Analyse</button></>}</div></div>
  <div className="dash-kpis" data-testid="dashboard-session-kpis">{sessionCards.map(card=><Metric key={card.label} {...card}/>)}</div>
  <div className="dash-two">
   <section className="dash-panel"><h2>Distribution des scènes</h2><p>Classe finale (CNN en l’absence de REINFORCE).</p>{distribution.map(({label,count})=><Bar key={label} label={label} value={count} max={history.length} display={String(count)}/>)}{!history.length&&<p className="dash-empty">Lancez une analyse ou une simulation pour renseigner ces indicateurs.</p>}</section>
   <section className="dash-panel"><h2>Décisions de l’agent</h2><p>Occurrences des actions reçues, hors réinitialisation.</p>{actions.map(({label,count})=><Bar key={label} label={label} value={count} max={maxActions} display={String(count)} tone="green"/>)}<div className="dash-inline-note">{s.disagreements.length} désaccord(s) entre les modèles · Les alertes ne constituent pas des erreurs confirmées.</div></section>
  </div>
  {!compact&&<section className="dash-panel"><h2>Comparaisons récentes</h2><p>Jusqu’à 8 dernières analyses, dans l’ordre chronologique. Les scores de confiance ne sont pas l’exactitude.</p>{recent.length?<div className="dash-table-wrap"><table><thead><tr><th>Scène prédite</th><th>Confiance CNN</th><th>Confiance RL</th><th>Δ confiance</th><th>Latence CNN / RL</th><th>Actions</th><th>Revue</th></tr></thead><tbody>{recent.map((a,i)=><tr key={i}><td>{sceneNames[a.result.baseline.label]??a.result.baseline.label}{a.result.focused&&a.result.focused.label!==a.result.baseline.label&&' → '+(sceneNames[a.result.focused.label]??a.result.focused.label)}</td><td>{pct(a.result.baseline.confidence)}</td><td>{a.result.focused?pct(a.result.focused.confidence):'—'}</td><td>{a.result.focused?delta(a.result.focused.confidence-a.result.baseline.confidence):'—'}</td><td>{fmt(a.result.baseline_ms,1)} / {fmt(a.result.focused_ms??null,1)} ms</td><td>{a.result.focused?a.result.steps:'—'}</td><td><span className={'dash-review'+(a.reasons.length?' dash-review-flag':'')}>{a.reasons.length?'À vérifier':'Sans alerte'}</span></td></tr>)}</tbody></table></div>:<p className="dash-empty">Aucune analyse récente.</p>}</section>}
  <section className="dash-science"><div className="dash-section-head"><div><h2>Évaluations scientifiques R4</h2><p>Résultats de test hors ligne, distincts des analyses interactives.</p></div><div className="dash-actions">{runs.length>0&&<a download="scenefocus-r4-kpi.csv" href={scienceExport}>Exporter R4 CSV</a>}{onNavigate&&<button className="dash-secondary" onClick={()=>onNavigate('Laboratoire')}>Laboratoire</button>}</div></div>
   {scienceStatus&&<p className="dash-empty" role="status">{scienceStatus}</p>}
   {runs.length>0&&<><div className="dash-condition"><label>Condition de test <select aria-label="Condition scientifique" value={condition} onChange={event=>setCondition(event.target.value)}>{conditions.map(c=><option key={c} value={c}>{c==='clean'?'Originale (clean)':c}</option>)}</select></label><span>{runs.length} seed(s) R4 importée(s) · {conditions.length} conditions distinctes</span></div><div className="dash-kpis dash-scientific-kpis">
    <Metric label="Exactitude CNN" value={pct(scienceCNN?.accuracy??null,2)} detail={`Moyenne sur ${scienceCNN?.n??0} seed(s)`}/>
    <Metric label="Exactitude REINFORCE" value={pct(scienceRL?.accuracy??null,2)} detail={`Moyenne sur ${scienceRL?.n??0} seed(s)`} tone="focus"/>
    <Metric label="Macro F1 REINFORCE" value={pct(scienceRL?.f1??null,2)} detail={`Moyenne sur ${scienceRL?.n??0} seed(s)`}/>
    <Metric label="Écart RL − CNN" value={delta(scienceGap.gap)} detail={gapDetail(scienceGap)}/>
   </div><div className="dash-two"><section className="dash-panel"><h3>Exactitude par méthode</h3>{scienceRows.map(row=><Bar key={row.method} label={methodNames[row.method]??row.method} value={row.accuracy??0} max={1} display={pct(row.accuracy,2)} tone={row.method==='reinforce'?'green':row.method==='oracle_grid'?'neutral':'cyan'}/>)}</section><section className="dash-panel"><h3>Latence hors ligne</h3>{scienceRows.map(row=><Bar key={row.method} label={methodNames[row.method]??row.method} value={row.latency??0} max={Math.max(1,...scienceRows.map(r=>r.latency??0))} display={fmt(row.latency,1,' ms')} tone={row.method==='reinforce'?'green':row.method==='oracle_grid'?'neutral':'cyan'}/>)}</section></div><p className="dash-science-foot">Moyennes non pondérées par seed sur la condition sélectionnée ; latences expérimentales non comparables directement à celles du service web. L’oracle exploite les labels et n’est pas déployable. Un écart RL − CNN n’est pas un gain tant que le test de McNemar apparié n’est pas significatif. Des métriques identiques entre seeds signalent des politiques équivalentes, pas une stabilité mesurée.</p></>}
  </section>
 </div>;
}
