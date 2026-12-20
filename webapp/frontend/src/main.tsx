import React,{useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
import Simulation from './Simulation';
type Prediction={label:string;confidence:number;probabilities:Record<string,number>};
type Frame={step:number;action:string;window_xyxy:number[];score:number|null};
type Result={baseline:Prediction;focused:Prediction|null;baseline_ms:number;focused_ms?:number;steps:number;stop_reason?:string;final_window?:number[];trajectory:Frame[]};
type Analysis={result:Result;width:number;height:number;reasons:string[];persisted?:boolean};
type GallerySample={id:string;label:string;url:string;source?:string};
type ScienceRun={seed:string;rows:{condition:string;method:string;accuracy:number;macro_f1:number;latency_ms:number}[]};
function Science(){
 const [runs,setRuns]=useState<ScienceRun[]>([]),[status,setStatus]=useState('Chargement…'),[seed,setSeed]=useState('');
 useEffect(()=>{fetch('/api/science').then(r=>{if(!r.ok)throw Error();return r.json()}).then(x=>{setRuns(x.runs);setSeed(x.runs[0]?.seed??'');setStatus(x.runs.length?'':'Aucun résultat R4 importé.')}).catch(()=>setStatus('Résultats indisponibles'))},[]);
 const rows=runs.find(r=>r.seed===seed)?.rows??[];
 return <section className="panel"><h2>Laboratoire scientifique R4</h2><p>Résultats mesurés hors ligne, distincts des KPI de session.</p>{status&&<p>{status}</p>}{runs.length>0&&<><select aria-label="Seed" value={seed} onChange={e=>setSeed(e.target.value)}>{runs.map(r=><option key={r.seed}>{r.seed}</option>)}</select><div style={{overflowX:'auto'}}><table><thead><tr>{['Condition','Méthode','Accuracy','Macro F1','Latence (ms)'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}><td>{r.condition}</td><td>{r.method}</td><td>{(100*r.accuracy).toFixed(2)} %</td><td>{(100*r.macro_f1).toFixed(2)} %</td><td>{r.latency_ms.toFixed(1)}</td></tr>)}</tbody></table></div></>}</section>
}
function App(){
 const [mode,setMode]=useState('loading'),[file,setFile]=useState<File|null>(null),[url,setUrl]=useState(''),[data,setData]=useState<Analysis|null>(null),[history,setHistory]=useState<Analysis[]>([]),[step,setStep]=useState(0),[playing,setPlaying]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState(''),[page,setPage]=useState('Dashboard');
 useEffect(()=>{let active=true;async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error();const x=await r.json();if(active){setMode(x.mode);setStorage(x.storage)}}catch{if(active)setMode('offline')}}void refresh();const timer=window.setInterval(refresh,15000);return()=>{active=false;clearInterval(timer)}},[]);
 useEffect(()=>{if(!file){setUrl('');return}const u=URL.createObjectURL(file);setUrl(u);return()=>URL.revokeObjectURL(u)},[file]);
 const [liveFrames,setLiveFrames]=useState<Frame[]>([]),[liveSize,setLiveSize]=useState<{width:number;height:number}|null>(null),[liveBaseline,setLiveBaseline]=useState<Prediction|null>(null),[imageSize,setImageSize]=useState<{width:number;height:number}|null>(null),[phase,setPhase]=useState(''),[dragging,setDragging]=useState(false);
 const [analysisGallery,setAnalysisGallery]=useState<GallerySample[]>([]),[galleryStatus,setGalleryStatus]=useState('Chargement…'),[galleryChoice,setGalleryChoice]=useState(''),[galleryLoading,setGalleryLoading]=useState(false);
 const galleryRequest=useRef(0);
 useEffect(()=>{let mounted=true;fetch('/api/gallery').then(r=>{if(!r.ok)throw Error();return r.json()}).then(x=>{if(mounted){setAnalysisGallery(x.images??[]);setGalleryStatus(x.images?.length?'':'Aucune image disponible.')}}).catch(()=>{if(mounted)setGalleryStatus('Banque indisponible : vous pouvez toujours importer une image.')});return()=>{mounted=false;galleryRequest.current++}},[]);
 const [workspace,setWorkspace]=useState(''),[storage,setStorage]=useState('session'),[recovery,setRecovery]=useState(''),[workspaceBusy,setWorkspaceBusy]=useState(false);

 async function createWorkspace(){if(busy||workspaceBusy)return;setWorkspaceBusy(true);try{const r=await fetch('/api/workspaces',{method:'POST'});if(!r.ok)throw Error();const x=await r.json();setWorkspace(x.key);setHistory([]);setData(null);setPlaying(false);setStep(0);setError('')}catch{setError('Création de clé indisponible')}finally{setWorkspaceBusy(false)}}
 async function restore(){if(busy||workspaceBusy)return;setWorkspaceBusy(true);try{const r=await fetch('/api/history',{headers:{'X-Workspace-Key':recovery}});if(!r.ok)throw Error();const x=await r.json();setWorkspace(recovery);setHistory(x.records.reverse());setData(null);setPlaying(false);setStep(0);setRecovery('');setError('')}catch{setError('Historique indisponible ou clé invalide')}finally{setWorkspaceBusy(false)}}
 const [budget,setBudget]=useState(10),[threshold,setThreshold]=useState(.6);
 const frames=busy?liveFrames:(data?.result.trajectory??liveFrames);
 const dims=data??liveSize??imageSize;
 const current=frames[step];
 const actionLabels:Record<string,string>={reset:'Image de départ',up:'Déplacement haut',down:'Déplacement bas',left:'Déplacement gauche',right:'Déplacement droite',shrink:'Réduction de fenêtre',stop:'Arrêt'};
 const actionText=(name:string)=>actionLabels[name.toLowerCase()]??name;
 function chooseFile(next:File|null){galleryRequest.current++;setGalleryChoice('');setGalleryLoading(false);setPlaying(false);setData(null);setLiveFrames([]);setLiveSize(null);setImageSize(null);setLiveBaseline(null);setStep(0);setPhase('');setError('');setFile(next)}
 async function chooseGallery(sample:GallerySample){
  if(busy||workspaceBusy)return;
  const request=++galleryRequest.current;setGalleryLoading(true);setError('');
  try{const response=await fetch(sample.url);if(!response.ok)throw Error('Image de la banque indisponible');const blob=await response.blob();if(request!==galleryRequest.current)return;chooseFile(new File([blob],sample.id+(blob.type==='image/png'?'.png':blob.type==='image/webp'?'.webp':'.jpg'),{type:blob.type}));setGalleryChoice(sample.id)}
  catch(e){if(request===galleryRequest.current){setError(String(e));setGalleryLoading(false)}}
 }
 useEffect(()=>{if(!playing)return;if(step>=frames.length-1){setPlaying(false);return}const t=window.setTimeout(()=>setStep(step+1),750);return()=>clearTimeout(t)},[playing,frames.length,step]);
 async function analyze(){
  if(!file||busy||workspaceBusy||galleryLoading)return;
  setBusy(true);setError('');setPlaying(false);setData(null);setLiveFrames([]);setLiveSize(null);setLiveBaseline(null);setStep(0);setPhase('Connexion au moteur');setPage('Analyse');
  try{
   const form=new FormData();form.append('file',file);form.append('steps',String(budget));form.append('threshold',String(threshold));
   const r=await fetch('/api/analyze/live',{method:'POST',body:form,headers:workspace?{'X-Workspace-Key':workspace}:{}});
   if(!r.ok||!r.body)throw Error('Analyse indisponible ('+r.status+')');
   const reader=r.body.getReader(),decoder=new TextDecoder();let buffer='',count=0,complete=false;
   const event=async(line:string)=>{
    if(!line.trim())return;
    const ev=JSON.parse(line);
    if(ev.type==='started'){setLiveSize({width:ev.width,height:ev.height});setPhase('Classification de l’image entière')}
    else if(ev.type==='baseline'){setLiveBaseline(ev.prediction);setPhase('Exploration de la région')}
    else if(ev.type==='frame'){setLiveFrames(prev=>[...prev,ev.frame]);setStep(count++);setPhase(actionText(ev.frame.action));await new Promise<void>(resolve=>window.setTimeout(resolve,560))}
    else if(ev.type==='complete'){const x:Analysis=ev.analysis;complete=true;setData(x);setHistory(h=>[x,...h]);setStep(Math.max(0,x.result.trajectory.length-1));setPhase('Analyse terminée')}
    else if(ev.type==='error')throw Error(ev.message);
   };
   try{while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let newline;while((newline=buffer.indexOf('\n'))!==-1){await event(buffer.slice(0,newline));buffer=buffer.slice(newline+1)}}
    buffer+=decoder.decode();if(buffer.trim())await event(buffer);if(!complete)throw Error('Flux interrompu avant le résultat final.');
   }finally{reader.releaseLock()}
  }catch(e){setError(String(e));setPhase('Analyse interrompue')}finally{setBusy(false)}
 }
 const paired=history.filter(x=>x.result.focused);
 const avg=(a:number[])=>a.length?(a.reduce((s,n)=>s+n,0)/a.length).toFixed(1):'—';
 const kpis=[['Analyses',history.length],['À vérifier',history.filter(x=>x.reasons.length).length],['Comparaisons RL',paired.length],['Latence CNN · ms',avg(history.map(x=>x.result.baseline_ms))],['Confiance CNN · %',avg(history.map(x=>100*x.result.baseline.confidence))],['Actions RL',avg(paired.map(x=>x.result.steps))]];
 const box=current?.window_xyxy;
 const isFinalFrame=!!data&&step===frames.length-1;
 const regionBox=isFinalFrame?(data.result.final_window??box):box;
 const validRegion=regionBox&&dims&&regionBox.length===4&&regionBox[0]>=0&&regionBox[1]>=0&&regionBox[2]<=dims.width&&regionBox[3]<=dims.height&&regionBox[2]>regionBox[0]&&regionBox[3]>regionBox[1];
 const crop=validRegion&&regionBox&&dims?{x:regionBox[0],y:regionBox[1],w:regionBox[2]-regionBox[0],h:regionBox[3]-regionBox[1],width:dims.width,height:dims.height}:null;
 const regionPercent=crop?100*crop.w*crop.h/(crop.width*crop.height):null;
 const livePrediction=data?.result.baseline??liveBaseline;
 const finalPrediction=data?.result.focused;
 const percent=(n:number)=>Math.round(n*100)+' %';
 const disagreements=paired.filter(x=>x.result.baseline.label!==x.result.focused?.label).length;
 const csv=()=>{const rows=[['CNN','RL','CNN confidence','RL confidence','CNN ms','RL ms','RL steps','Review'],...history.map(x=>[x.result.baseline.label,x.result.focused?.label??'',x.result.baseline.confidence,x.result.focused?.confidence??'',x.result.baseline_ms,x.result.focused_ms??'',x.result.steps,x.reasons.length?'yes':'no'])];return rows.map(r=>r.join(',')).join('\n')};
 return <div className="shell"><aside><div className="brand"><span className="brand-mark">SF</span><div><h2>SceneFocus</h2><small>Vision intelligence</small></div></div><div className="nav-label">ESPACE DE TRAVAIL</div>{['Dashboard','Simulation','Analyse','Laboratoire','Historique','Configuration'].map(p=><button key={p} className={page===p?'active':''} onClick={()=>setPage(p)}><span className="nav-icon">{({Dashboard:"▦",Simulation:"▷",Analyse:"◎",Laboratoire:"◫",Historique:"≡",Configuration:"⚙"} as Record<string,string>)[p]}</span>{p}</button>)}<p className="engine-status" role='status'>État moteur : {({loading:'Connexion…',offline:'API inaccessible',absent:'Modèles indisponibles',cnn:'CNN seul',full:'CNN + REINFORCE'} as Record<string,string>)[mode]??mode}</p></aside><main><header><div><h1>{page==="Analyse"?"Studio d’analyse":page==="Dashboard"?"Vue d’ensemble":page}</h1><p>{page==="Analyse"?"Explorez une image et suivez les décisions de l’agent.":page==="Dashboard"?"Classification de scènes et activité de la session.":""}</p></div><span className="header-chip">CNN + apprentissage par renforcement</span></header>
 <div hidden={page!=='Simulation'}><Simulation mode={mode} onResult={a=>setHistory(h=>[a,...h])}/></div>
 {page==='Dashboard'&&<><section className="kpis">{kpis.map(([k,v])=><article key={k}><small>{k}</small><strong>{v}</strong></article>)}</section><section className="panel"><h2>Distribution des scènes</h2>{['buildings','forest','glacier','mountain','sea','street'].map(c=>{const n=history.filter(x=>(x.result.focused??x.result.baseline).label===c).length;return <div className="bar" key={c}><span>{c}</span><progress max={Math.max(1,history.length)} value={n}/><b>{n}</b></div>})}<p>Confiance ≠ exactitude. Indicateurs de session uniquement.</p></section><section className="panel"><h2>Supervision des décisions IA</h2><div className="bar"><span>Désaccords CNN / RL</span><progress max={Math.max(1,paired.length)} value={disagreements}/><b>{disagreements}/{paired.length}</b></div><div className="bar"><span>Revue humaine</span><progress max={Math.max(1,history.length)} value={history.filter(x=>x.reasons.length).length}/><b>{history.filter(x=>x.reasons.length).length}/{history.length}</b></div><p>Les alertes signalent des cas à examiner, pas des erreurs confirmées.</p></section><button onClick={()=>setPage('Simulation')}>Lancer une simulation</button> <button className="secondary" onClick={()=>setPage('Analyse')}>Nouvelle analyse</button></>}
 {page==='Analyse'&&<div className="analysis-grid">
  <section className="panel studio">
   <div className="panel-heading"><div><h2>Image et trajectoire</h2><p>{busy?"Événements réels du moteur · affichage séquentiel des décisions.":"Comparez la scène entière et la région sélectionnée par l’agent."}</p></div><span className={'signal '+(busy?'running':data?'done':'')}>{busy?'● Direct':data?'✓ Terminé':'En attente'}</span></div>
   <section className="analysis-gallery" aria-label="Banque d’images pour analyse"><div className="analysis-gallery-head"><h3>Choisir une image de la banque</h3><span>{galleryLoading?'Chargement de l’image…':galleryChoice?'Image sélectionnée':'ou importer ci-dessous'}</span></div>{galleryStatus&&<small role="status">{galleryStatus}</small>}<div className="analysis-gallery-grid">{analysisGallery.map(sample=><button type="button" className={'analysis-gallery-card'+(galleryChoice===sample.id?' selected':'')} key={sample.id} data-testid="analysis-gallery-image" aria-pressed={galleryChoice===sample.id} disabled={busy||workspaceBusy||galleryLoading} onClick={()=>void chooseGallery(sample)}><img src={sample.url} alt={sample.label}/><span>{sample.label}</span><small>{sample.source?.includes('synthétique')?'Synthétique':'Intel · test'}</small></button>)}</div></section>
   <div className={'upload-row '+(dragging?'dragging':'')} onDragOver={e=>{e.preventDefault();if(!busy&&!galleryLoading)setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);if(!busy)chooseFile(e.dataTransfer.files[0]??null)}}>
    <label className="file-picker"><span className="upload-icon">↑</span><span>{file?file.name:'Choisir une image'}<small>JPEG, PNG ou WEBP · 15 Mo max.</small></span><input type="file" accept="image/jpeg,image/png,image/webp" disabled={busy} onChange={e=>chooseFile(e.target.files?.[0]??null)}/></label>
    <button className="primary" disabled={!file||busy||workspaceBusy||galleryLoading||!['cnn','full'].includes(mode)} onClick={analyze}>{busy?'Analyse en cours…':'Analyser'}</button>
   </div>
   {error&&<p className="error" role="alert">{error}</p>}
   <div className="comparison-workbench" aria-label="Comparaison visuelle des images">
    <div className="compare-pane"><div className="compare-title"><span><i className="channel-dot cnn-dot"/>Image entière · CNN</span><span className="channel-label">Source</span></div>
     <div className="viewer" data-testid="original-view">{url?<div className="stage" style={{width:dims?`min(100%, ${Math.max(1,Math.round(320*dims.width/dims.height))}px)`:"min(100%, 320px)"}}><img src={url} alt="Image entière analysée par le CNN" onLoad={e=>setImageSize({width:e.currentTarget.naturalWidth,height:e.currentTarget.naturalHeight})}/>{crop&&dims&&<div className="roi" data-testid="roi-overlay" style={{left:100*crop.x/dims.width+'%',top:100*crop.y/dims.height+'%',width:100*crop.w/dims.width+'%',height:100*crop.h/dims.height+'%'}}><span>{current?actionText(current.action):'ROI'}</span></div>}</div>:<div className="viewer-empty"><div className="target-icon"><i/></div><h3>Image source</h3><p>Choisissez une scène de la banque ou importez une image.</p></div>}</div>
     <div className="compare-readout"><span>{dims?dims.width+' × '+dims.height+' px':'—'}</span><strong>{livePrediction?livePrediction.label+' · '+percent(livePrediction.confidence):'Prédiction en attente'}</strong></div>
    </div>
    <div className="compare-pane focused-pane"><div className="compare-title"><span><i className="channel-dot rl-dot"/>Région explorée · REINFORCE</span><span className="channel-label">{busy?'Direct':isFinalFrame&&crop?'Finale':playing?'Relecture':crop?'Étape '+(current?.step??0):'En attente'}</span></div>
     <div className="viewer crop-viewer" data-testid="focused-view">{url&&crop?<div className="crop-stage" data-testid="region-crop" data-window={JSON.stringify([crop.x,crop.y,crop.x+crop.w,crop.y+crop.h])} style={{width:`min(100%, ${Math.max(1,Math.round(320*crop.w/crop.h))}px)`,aspectRatio:`${crop.w} / ${crop.h}`}}><img src={url} alt="Recadrage réel de la région sélectionnée" style={{width:100*crop.width/crop.w+'%',left:-100*crop.x/crop.w+'%',top:-100*crop.y/crop.h+'%'}}/><div className="crop-corners" aria-hidden="true"/></div>:<div className="viewer-empty"><div className="target-icon"><i/></div><h3>{data&&!finalPrediction?'CNN seul':'Région en attente'}</h3><p>{data&&!finalPrediction?'Politique REINFORCE indisponible.':'Les régions apparaîtront à chaque décision réelle.'}</p></div>}</div>
     <div className="compare-readout"><span>{crop?`${crop.w} × ${crop.h} px · ${regionPercent?.toFixed(1)} % de l’image`:'—'}</span><strong>{isFinalFrame&&finalPrediction?finalPrediction.label+' · '+percent(finalPrediction.confidence):current?.score!=null?'Score région '+current.score.toFixed(3):'Score en attente'}</strong></div>
    </div>
   </div>
   {crop&&<div className="region-coordinate"><span>Fenêtre [x₀, y₀, x₁, y₁] : <b>{crop.x}, {crop.y}, {crop.x+crop.w}, {crop.y+crop.h}</b></span><span>{current?actionText(current.action):'Région'}{isFinalFrame?' · région finale utilisée par le modèle':''}</span></div>}
   <div className="viewer-footer"><span>{dims?dims.width+' × '+dims.height+' px · affichage agrandi':'Aucune image analysée'}</span><span>{busy?phase:data?'Résultat calculé':'Prêt à analyser'}</span></div>
   {frames.length>0&&<div className="controls"><button className="secondary" disabled={busy} onClick={()=>{if(step===frames.length-1)setStep(0);setPlaying(!playing)}}>{playing?'Pause':'Lecture'}</button><input aria-label="Étape" type="range" min="0" max={frames.length-1} value={step} disabled={busy} onChange={e=>{setPlaying(false);setStep(+e.target.value)}}/><span>{step+1}/{frames.length}</span></div>}
  </section>
  <section className="panel trace"><div className="panel-heading"><div><h2>Activité de l’agent</h2><p>{busy?'Événements reçus du serveur':'Trajectoire réelle de la dernière analyse'}</p></div></div>
   <div className="trace-metrics"><div><small>Actions</small><strong>{frames.length?Math.max(0,frames.length-1):'—'}</strong></div><div><small>Budget</small><strong>{budget}</strong></div></div>
   <div className="trace-status"><span className={busy?'pulse-dot':'idle-dot'}/>{playing?'Relecture de la trajectoire':phase||'En attente d’une image'}</div>
   <ol className="timeline">{frames.map((f,i)=><li className={i===step?'selected':''} key={i}><button disabled={busy} onClick={()=>{setPlaying(false);setStep(i)}}><span className="timeline-dot"/><span><b>{actionText(f.action)}</b><small>Étape {f.step}{f.score!=null?' · Score '+f.score.toFixed(3):''}</small></span><span className="step-count">{String(i+1).padStart(2,'0')}</span></button></li>)}</ol>
   {!frames.length&&<p className="muted">{busy?'En attente des premières décisions…':'Aucune action enregistrée.'}</p>}
   {data?.result.stop_reason&&<p className="stop-reason">Fin : {data.result.stop_reason}</p>}
  </section>
  <section className="panel result-deck"><div className="panel-heading"><div><h2>Comparaison des modèles</h2><p>Confiances calculées, et non mesures d’exactitude.</p></div>{data&&<a className="export-link" download="analysis.json" href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(data))}>Exporter JSON</a>}</div>
  <div className="predictions">{[[livePrediction,'CNN · Image entière'],[finalPrediction,'REINFORCE · Région finale']].map(([p,label],i)=>{const prediction=p as Prediction|null|undefined;return <article key={i}><small>{label as string}</small><strong>{prediction?prediction.label:'—'}</strong><div className="confidence"><span>{prediction?percent(prediction.confidence):'En attente'}</span>{prediction&&<progress max={1} value={prediction.confidence}/>}</div></article>})}</div>
  {data&&<><p>{workspace&&(data.persisted?'Historique enregistré.':'Sauvegarde distante indisponible : résultat local.')}</p><div className="diagnostic"><h3>Diagnostic du système IA</h3><p>{data.reasons.join(' · ')||'Aucune alerte selon les critères configurés.'}</p><strong>{data.reasons.length?'Recommandation : revue humaine avant utilisation.':data.result.focused?'Recommandation : comparer la région sélectionnée et la scène complète.':'Recommandation : résultat CNN seul, politique RL indisponible.'}</strong></div><h3>Probabilités par classe</h3><div className="probability-grid">{Object.entries(data.result.baseline.probabilities).map(([label,p])=><div key={label} className="prob-card"><b>{label}</b><div className="bar"><span>CNN</span><progress max={1} value={p}/><b>{percent(p)}</b></div>{data.result.focused&&<div className="bar rl"><span>RL</span><progress max={1} value={data.result.focused.probabilities[label]}/><b>{percent(data.result.focused.probabilities[label])}</b></div>}</div>)}</div></>}
  </section>
 </div>}
 {page==='Configuration'&&<section className='panel'><h2>Paramètres du système intelligent</h2><p>État du moteur : {mode} · Stockage : {storage}</p><label>Budget REINFORCE : {budget} actions <input type='range' min='1' max='10' value={budget} onChange={e=>setBudget(+e.target.value)}/></label><p><label>Seuil de revue humaine : {Math.round(threshold*100)} % <input type='range' min='0' max='1' step='.05' value={threshold} onChange={e=>setThreshold(+e.target.value)}/></label></p><p>Ces paramètres s'appliquent aux prochaines analyses. La confiance ne garantit pas la justesse.</p></section>}{page==='Laboratoire'&&<Science/>}{page==='Historique'&&<section className="panel"><h2>Historique privé</h2>{storage==='postgresql'&&<><button disabled={busy||workspaceBusy} onClick={createWorkspace}>Créer un espace privé</button>{workspace&&<details><summary>Clé de récupération privée</summary><code>{workspace}</code></details>}<input type='password' aria-label='Clé de récupération' value={recovery} onChange={e=>setRecovery(e.target.value)}/><button disabled={busy||workspaceBusy} onClick={restore}>Restaurer</button></>}{error&&<p role='alert'>{error}</p>}<p>Les images ne sont pas conservées. Sans clé, historique local à la session.</p>{history.map((x,i)=><p key={i}>{x.result.baseline.label} → {x.result.focused?.label??'CNN seul'} · {x.reasons.length?'À vérifier':'Sans alerte'}</p>)}{!history.length&&<p>Aucune analyse.</p>}<a download="scenefocus-history.csv" href={'data:text/csv;charset=utf-8,'+encodeURIComponent(csv())}>Exporter CSV</a> <button disabled={busy||workspaceBusy} onClick={()=>{setHistory([]);setData(null);setLiveFrames([]);setLiveSize(null);setLiveBaseline(null);setPlaying(false);setStep(0);setPhase('')}}>Effacer la session</button></section>}</main></div>
}
createRoot(document.getElementById('root')!).render(<App/>);
