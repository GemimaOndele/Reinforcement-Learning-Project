import React,{useEffect,useRef,useState} from 'react';

type Prediction={label:string;confidence:number;probabilities:Record<string,number>};
type Frame={step:number;action:string;window_xyxy:number[];score:number|null};
type Analysis={result:{baseline:Prediction;focused:Prediction|null;baseline_ms:number;focused_ms?:number;steps:number;trajectory:Frame[];final_window?:number[]};width:number;height:number;reasons:string[];persisted?:boolean};
type Sample={id:string;label:string;url:string;source?:string};
type Scenario={id:string;label:string};
type Trial={image:Sample;scenario:Scenario;analysis:Analysis;preview:string};
const conditions:Scenario[]=[{id:'original',label:'Originale'},{id:'blur',label:'Flou'},{id:'bright',label:'Luminosité + '},{id:'dark',label:'Luminosité −'},{id:'noise',label:'Bruit'},{id:'contrast',label:'Contraste'},{id:'occlusion',label:'Occultation'},{id:'jpeg',label:'Compression'}];
const actionNames:Record<string,string>={reset:'Fenêtre initiale',down:'Vers le bas',up:'Vers le haut',left:'Vers la gauche',right:'Vers la droite',shrink:'Réduction',stop:'Arrêt'};
const percent=(n:number)=>Math.round(n*100)+' %';
const sleep=(ms:number)=>new Promise<void>(resolve=>window.setTimeout(resolve,ms));

export default function Simulation({mode,onResult}:{mode:string;onResult:(a:Analysis)=>void}){
 const [gallery,setGallery]=useState<Sample[]>([]),[selected,setSelected]=useState<string[]>([]),[scenarios,setScenarios]=useState<string[]>(['original','blur','bright']),[running,setRunning]=useState(false),[error,setError]=useState(''),[phase,setPhase]=useState('Prêt'),[trials,setTrials]=useState<Trial[]>([]),[current,setCurrent]=useState<{image:Sample;scenario:Scenario;preview:string}|null>(null),[frames,setFrames]=useState<Frame[]>([]),[size,setSize]=useState<{width:number;height:number}|null>(null),[baseline,setBaseline]=useState<Prediction|null>(null),[activeResult,setActiveResult]=useState<Analysis|null>(null),[position,setPosition]=useState(0),[total,setTotal]=useState(0);
 const stop=useRef(false),urls=useRef<string[]>([]),busyRef=useRef(false);
 useEffect(()=>{let mounted=true;fetch('/api/gallery').then(r=>{if(!r.ok)throw Error('Galerie indisponible');return r.json()}).then(x=>{if(mounted){setGallery(x.images);setSelected(x.images.slice(0,1).map((i:Sample)=>i.id));if(!x.images.length)setError('Aucune image disponible.')}}).catch(e=>{if(mounted)setError(String(e))});return()=>{mounted=false;stop.current=true;urls.current.forEach(URL.revokeObjectURL)}},[]);
 function toggle<T>(set:React.Dispatch<React.SetStateAction<T[]>>,value:T){set(a=>a.includes(value)?a.filter(x=>x!==value):[...a,value])}
 async function launch(){
  if(busyRef.current||!selected.length||!scenarios.length||mode!=='full')return;
  busyRef.current=true;stop.current=false;setRunning(true);setError('');setTrials([]);setPosition(0);setCurrent(null);setFrames([]);setActiveResult(null);setBaseline(null);setSize(null);
  urls.current.forEach(URL.revokeObjectURL);urls.current=[];
  const samples=gallery.filter(i=>selected.includes(i.id)),cases=conditions.filter(c=>scenarios.includes(c.id));
  setTotal(samples.length*cases.length);
  try{
   for(const image of samples){for(const scenario of cases){
    if(stop.current)return;
    setPhase('Préparation de la scène');setFrames([]);setActiveResult(null);setBaseline(null);setSize(null);
    const prepared=await fetch('/api/gallery/'+encodeURIComponent(image.id)+'?scenario='+encodeURIComponent(scenario.id));
    if(!prepared.ok)throw Error('Préparation indisponible ('+prepared.status+')');
    const blob=await prepared.blob(),preview=URL.createObjectURL(blob);urls.current.push(preview);
    setCurrent({image,scenario,preview});setPhase('Classification CNN');
    const form=new FormData();form.append('file',new File([blob],image.id+'-'+scenario.id+'.png',{type:blob.type}));form.append('steps','10');form.append('threshold','.6');
    const response=await fetch('/api/analyze/live',{method:'POST',body:form});
    if(!response.ok||!response.body)throw Error('Analyse indisponible ('+response.status+')');
    const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',result:Analysis|null=null;
    const event=async(line:string)=>{if(!line.trim())return;const ev=JSON.parse(line);
     if(ev.type==='started'){setSize({width:ev.width,height:ev.height});setPhase('Classification CNN')}
     else if(ev.type==='baseline'){setBaseline(ev.prediction);setPhase('Exploration REINFORCE')}
     else if(ev.type==='frame'){setFrames(old=>[...old,ev.frame]);setPhase(actionNames[ev.frame.action.toLowerCase()]??ev.frame.action);await sleep(600)}
     else if(ev.type==='complete'){result=ev.analysis;setActiveResult(ev.analysis);setPhase('Résultat enregistré')}
     else if(ev.type==='error')throw Error(ev.message);
    };
    try{while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let n;while((n=buffer.indexOf('\n'))!==-1){await event(buffer.slice(0,n));buffer=buffer.slice(n+1)}}buffer+=decoder.decode();if(buffer.trim())await event(buffer)}finally{reader.releaseLock()}
    if(!result)throw Error('Flux interrompu avant le résultat');
    const a:Analysis=result;setTrials(old=>[...old,{image,scenario,analysis:a,preview}]);onResult(a);setPosition(p=>p+1);if(!stop.current)await sleep(800)
   }}
   if(!stop.current)setPhase('Simulation terminée');
  }catch(e){setError(String(e));setPhase('Simulation interrompue')}finally{if(stop.current)setPhase('Simulation arrêtée');setRunning(false);busyRef.current=false}
 }
 const latest=frames[frames.length-1],box=activeResult?.result.final_window??latest?.window_xyxy;
 const region=box&&size&&box.length===4?{x:box[0],y:box[1],w:box[2]-box[0],h:box[3]-box[1]}:null;
 const mean=(values:number[])=>values.length?(values.reduce((a,b)=>a+b,0)/values.length).toFixed(1):'—';
 const agreement=trials.filter(t=>t.analysis.result.baseline.label===t.analysis.result.focused?.label).length;
 const baselineFor=(t:Trial)=>trials.find(x=>x.image.id===t.image.id&&x.scenario.id==='original');
 return <div className="sim-console">
  <section className="sim-top"><div><div className="sim-eyebrow"><span className={running?'pulse-dot':'idle-dot'}/> {running?'MOTEUR EN DIRECT':'CENTRE DE SIMULATION'}</div><h2>Laboratoire visuel</h2><p>Choisissez les scènes et les perturbations. Le moteur exécute automatiquement chaque comparaison avec les modèles entraînés.</p></div><div className="sim-launch"><button data-testid="simulation-launch" disabled={running||mode!=='full'||!selected.length||!scenarios.length} onClick={launch}>{running?'Simulation en cours…':'▶ Lancer la simulation'}</button>{running&&<button className="sim-stop" onClick={()=>{stop.current=true;setPhase('Arrêt après la scène en cours')}}>Arrêter après la scène</button>}</div></section>
  <div className="sim-grid">
   <section className="sim-library"><div className="sim-heading"><h3>Banque d’images</h3><span>{selected.length}/{gallery.length}</span></div><div className="sim-gallery">{gallery.map(i=><button type="button" key={i.id} disabled={running} aria-pressed={selected.includes(i.id)} className={'sim-thumb '+(selected.includes(i.id)?'picked':'')} onClick={()=>toggle(setSelected,i.id)}><img src={i.url} alt={i.label}/><span>{i.label}<small>{i.source?.includes('synthétique')?'Synthétique':'Intel · test'}</small></span><b>{selected.includes(i.id)?'✓':'+'}</b></button>)}</div><button className="sim-select" disabled={running||!gallery.length} onClick={()=>setSelected(selected.length===gallery.length?[]:gallery.map(i=>i.id))}>{selected.length===gallery.length?'Tout désélectionner':'Sélectionner toutes les images'}</button>
    <div className="sim-heading"><h3>Scénarios</h3><span>{scenarios.length}</span></div><div className="scenario-pills">{conditions.map(c=><button key={c.id} disabled={running} aria-pressed={scenarios.includes(c.id)} className={scenarios.includes(c.id)?'picked':''} onClick={()=>toggle(setScenarios,c.id)}>{c.label}</button>)}</div><small>Galerie incluse : scènes synthétiques originales ; images Intel disponibles si le jeu de données est installé. Les perturbations sont appliquées aux pixels réellement transmis au CNN et à REINFORCE.</small>
   </section>
   <section className="sim-stage"><div className="sim-heading"><h3>{current?current.image.label+' / '+current.scenario.label:'Scène en attente'}</h3><span className="sim-live">{running?'● DIRECT':phase}</span></div>
    <div className="sim-pipeline">{['Entrée','CNN','REINFORCE','Résultat'].map((s,i)=><div key={s} className={current&&(i===0||i===1&&baseline||i===2&&latest||i===3&&activeResult)?'lit':''}><i>{i+1}</i>{s}</div>)}</div>
    <div className="sim-views"><figure><figcaption>01 / SOURCE ORIGINALE</figcaption>{current?<img src={current.image.url} alt="Scène originale"/>:<div className="sim-empty">Sélectionnez une image</div>}</figure>
    <figure><figcaption>02 / ENTRÉE CNN</figcaption>{current?<div className="sim-input"><img src={current.preview} alt="Image réellement traitée"/>{region&&size&&<div data-testid="simulation-roi" className="sim-roi" style={{left:100*region.x/size.width+'%',top:100*region.y/size.height+'%',width:100*region.w/size.width+'%',height:100*region.h/size.height+'%'}}/>}</div>:<div className="sim-empty">Scénario</div>}<strong>{baseline?baseline.label+' · '+percent(baseline.confidence):'—'}</strong></figure>
    <figure><figcaption>03 / RÉGION REINFORCE</figcaption>{current&&region&&size&&region.w>0&&region.h>0?<div className="sim-crop" data-testid="simulation-crop" style={{aspectRatio:region.w+'/'+region.h}}><img src={current.preview} alt="Recadrage réel" style={{width:100*size.width/region.w+'%',left:-100*region.x/region.w+'%',top:-100*region.y/region.h+'%'}}/></div>:<div className="sim-empty">Trajectoire</div>}<strong>{activeResult?.result.focused?activeResult.result.focused.label+' · '+percent(activeResult.result.focused.confidence):latest?.score!=null?'Score '+latest.score.toFixed(3):'—'}</strong></figure></div>
    <div className="sim-footer"><span>{phase}</span><span>{region&&size?Math.round(100*region.w*region.h/(size.width*size.height))+' % de la scène':''}</span><span>{position}/{total||selected.length*scenarios.length} essais</span></div><progress max={total||1} value={position}/>
    <div className="sim-events" aria-label="Actions réelles">{frames.map((f,i)=><span key={i} className={i===frames.length-1?'current':''}>{actionNames[f.action.toLowerCase()]??f.action}{f.score!=null?' '+f.score.toFixed(2):''}</span>)}</div>
    {error&&<p role="alert" className="sim-error">{error}</p>}
   </section>
   <section className="sim-metrics"><h3>Indicateurs de simulation</h3><div className="sim-stat"><small>Essais terminés</small><strong data-testid="simulation-completed">{trials.length}</strong><progress max={total||1} value={trials.length}/></div><div className="sim-stat"><small>Accord CNN / RL</small><strong>{trials.length?percent(agreement/trials.length):'—'}</strong></div><div className="sim-stat"><small>Actions RL moyennes</small><strong>{mean(trials.map(t=>t.analysis.result.steps))}</strong></div><div className="sim-stat"><small>Latence CNN · ms</small><strong>{mean(trials.map(t=>t.analysis.result.baseline_ms))}</strong></div><div className="sim-stat"><small>Confiance RL moyenne</small><strong>{mean(trials.flatMap(t=>t.analysis.result.focused?[100*t.analysis.result.focused.confidence]:[]))}{trials.length?' %':''}</strong></div><small>Mesures de la session, pas accuracy scientifique. Le rythme visuel est distinct de la latence.</small></section>
  </div>
  <section className="sim-results"><div className="sim-heading"><h3>Comparaisons par scénario</h3>{trials.length>0&&<a download="scenefocus-simulation.json" href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(trials.map(({image,scenario,analysis})=>({image,scenario,analysis}))))}>Exporter les résultats</a>}</div>{!trials.length?<p>Les résultats et miniatures apparaissent automatiquement à la fin de chaque essai.</p>:<><div className="sim-charts"><div><h4>Confiances par essai</h4>{trials.map((t,i)=><div className="sim-chart-row" key={i}><span>{t.image.label} · {t.scenario.label}</span><div><progress max={1} value={t.analysis.result.baseline.confidence}/><progress className="sim-rl-bar" max={1} value={t.analysis.result.focused?.confidence??0}/></div><b>{percent(t.analysis.result.baseline.confidence)} / {t.analysis.result.focused?percent(t.analysis.result.focused.confidence):'—'}</b></div>)}<small>Bleu : CNN · Vert : REINFORCE</small></div><div><h4>Latences par essai (ms)</h4>{trials.map((t,i)=><div className="sim-chart-row" key={i}><span>{t.image.label} · {t.scenario.label}</span><div><progress max={Math.max(1,...trials.flatMap(r=>[r.analysis.result.baseline_ms,r.analysis.result.focused_ms??0]))} value={t.analysis.result.baseline_ms}/><progress className="sim-rl-bar" max={Math.max(1,...trials.flatMap(r=>[r.analysis.result.baseline_ms,r.analysis.result.focused_ms??0]))} value={t.analysis.result.focused_ms??0}/></div><b>{t.analysis.result.baseline_ms.toFixed(1)} / {t.analysis.result.focused_ms?.toFixed(1)??'—'}</b></div>)}<small>Mesures serveur, hors animation</small></div></div><div className="sim-table-wrap"><table><thead><tr><th>Scène</th><th>Scénario</th><th>Entrée traitée</th><th>CNN</th><th>REINFORCE</th><th>Δ confiance CNN vs original</th><th>Actions</th></tr></thead><tbody>{trials.map((t,i)=>{const a=t.analysis.result,base=baselineFor(t);return <tr data-testid="simulation-row" key={i}><td>{t.image.label}</td><td>{t.scenario.label}</td><td><img src={t.preview} alt={t.scenario.label}/></td><td>{a.baseline.label} · {percent(a.baseline.confidence)}</td><td>{a.focused?a.focused.label+' · '+percent(a.focused.confidence):'—'}</td><td>{base?(100*(a.baseline.confidence-base.analysis.result.baseline.confidence)).toFixed(1)+' pts':'—'}</td><td>{a.steps}</td></tr>})}</tbody></table></div></>}</section>
 </div>
}
