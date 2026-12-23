import React,{useEffect,useRef,useState} from 'react';
import {followScene} from './screenDirector';
import './VideoStudio.css';
import realVideoCatalog from './realVideoCatalog';

type Prediction={label:string;confidence:number;probabilities:Record<string,number>};
type Frame={step:number;action:string;window_xyxy:number[];score:number|null};
type Analysis={result:{baseline:Prediction;focused:Prediction|null;baseline_ms:number;focused_ms?:number;steps:number;trajectory:Frame[];final_window?:number[];stop_reason?:string};width:number;height:number;reasons:string[];persisted?:boolean;media?:{kind:'video';label:string;timestamp_seconds:number}};
type Source={id:string;label:string;url:string;poster?:string;provenance:string;author?:string;license?:string;licenseUrl?:string;sourceUrl?:string;sha256?:string};
type Observation={timestamp:number;preview:string;analysis:Analysis};
type Props={mode:string;onResult:(a:Analysis)=>void;workspace?:string;autoStartToken?:number;onFinished?:(success:boolean)=>void;onRunningChange?:(running:boolean)=>void};

const realClips:Source[]=realVideoCatalog;
const clips:Source[]=[
 ...realClips,
 {id:'buildings',label:'Architecture urbaine',url:'/videos/buildings.webm',poster:'/gallery/buildings.jpg',provenance:'Caméra synthétique · 5 s'},
 {id:'forest',label:'Forêt',url:'/videos/forest.webm',poster:'/gallery/forest.jpg',provenance:'Caméra synthétique · 5 s'},
 {id:'sea',label:'Littoral',url:'/videos/sea.webm',poster:'/gallery/sea.jpg',provenance:'Caméra synthétique · 5 s'},
];
const actionLabels:Record<string,string>={reset:'Fenêtre initiale',down:'Vers le bas',up:'Vers le haut',left:'Vers la gauche',right:'Vers la droite',shrink:'Réduction',stop:'Arrêt'};
const pct=(v:number)=>Math.round(v*100)+' %';
const milliseconds=(v:number|undefined)=>typeof v==='number'?v.toFixed(1)+' ms':'—';

function aborted(signal:AbortSignal){if(signal.aborted)throw new DOMException('Analyse annulée','AbortError')}
function waitMedia(el:HTMLVideoElement,event:string,signal:AbortSignal,perform?:()=>void):Promise<void>{
 return new Promise((resolve,reject)=>{
  const finish=(error?:Error)=>{window.clearTimeout(timer);el.removeEventListener(event,onEvent);el.removeEventListener('error',onError);signal.removeEventListener('abort',onAbort);error?reject(error):resolve()};
  const onEvent=()=>finish(),onError=()=>finish(Error('Le navigateur ne peut pas décoder cette vidéo. Essayez un fichier MP4/H.264 ou WebM.')),onAbort=()=>finish(new DOMException('Analyse annulée','AbortError'));
  const timer=window.setTimeout(()=>finish(Error('Délai de décodage vidéo dépassé.')),12000);
  el.addEventListener(event,onEvent,{once:true});el.addEventListener('error',onError,{once:true});signal.addEventListener('abort',onAbort,{once:true});
  if(signal.aborted){onAbort();return}
  try{perform?.()}catch(e){finish(e instanceof Error?e:Error(String(e)))}
 });
}
async function capture(video:HTMLVideoElement,at:number,signal:AbortSignal){
 aborted(signal);
 if(Math.abs(video.currentTime-at)>0.001||video.seeking)await waitMedia(video,'seeked',signal,()=>{video.currentTime=at});
 if(video.readyState<2)await waitMedia(video,'loadeddata',signal);
 aborted(signal);
 const maxDimension=1280,scale=Math.min(1,maxDimension/Math.max(video.videoWidth,video.videoHeight));
 const canvas=document.createElement('canvas');canvas.width=Math.max(1,Math.round(video.videoWidth*scale));canvas.height=Math.max(1,Math.round(video.videoHeight*scale));
 const context=canvas.getContext('2d');if(!context)throw Error('Capture vidéo indisponible dans ce navigateur.');
 context.drawImage(video,0,0,canvas.width,canvas.height);
 const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('Image vidéo illisible.')),'image/jpeg',.92));
 aborted(signal);return {blob,width:canvas.width,height:canvas.height,timestamp:video.currentTime};
}

export default function VideoStudio({mode,onResult,workspace='',autoStartToken=0,onFinished,onRunningChange}:Props){
 const [source,setSource]=useState<Source>(clips[0]),[sampleCount,setSampleCount]=useState(3),[duration,setDuration]=useState<number|null>(null),[running,setRunning]=useState(false),[phase,setPhase]=useState('Prêt'),[error,setError]=useState(''),[targetCount,setTargetCount]=useState(0),[observations,setObservations]=useState<Observation[]>([]),[current,setCurrent]=useState<{timestamp:number;preview:string;width:number;height:number}|null>(null),[prediction,setPrediction]=useState<Prediction|null>(null),[focused,setFocused]=useState<Prediction|null>(null),[frames,setFrames]=useState<Frame[]>([]),[finalBox,setFinalBox]=useState<number[]|undefined>();
 useEffect(()=>{if(!running&&phase!=='Échantillonnage terminé'&&phase!=='Image enregistrée')return;
  if(phase==='Résultat enregistré'||phase==='Échantillonnage terminé'){followScene('.video-results .video-panel-title','Observations vidéo · '+observations.length+'/'+targetCount);return}
  if(phase.startsWith('Extraction')||phase==='Décodage de la vidéo'){followScene('.video-player-wrap video',phase);return}
  followScene(frames.length?'.video-roi, .video-workbench':'.video-workbench',phase);
 },[running,phase,frames.length,observations.length,targetCount]);
 const player=useRef<HTMLVideoElement>(null),busy=useRef(false),stop=useRef(false),abortRef=useRef<AbortController|null>(null),frameUrls=useRef<string[]>([]),localUrl=useRef<string|null>(null),mounted=useRef(true),token=useRef(0);
 const handlers=useRef({onResult,onFinished,onRunningChange});handlers.current={onResult,onFinished,onRunningChange};
 const clear=()=>{frameUrls.current.forEach(URL.revokeObjectURL);frameUrls.current=[];setObservations([]);setCurrent(null);setPrediction(null);setFocused(null);setFrames([]);setFinalBox(undefined);setTargetCount(0)};
 useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;abortRef.current?.abort();if(busy.current)handlers.current.onRunningChange?.(false);frameUrls.current.forEach(URL.revokeObjectURL);if(localUrl.current)URL.revokeObjectURL(localUrl.current)}},[]);
 function choose(next:Source){
  if(busy.current)return;
  if(localUrl.current&&localUrl.current!==next.url){URL.revokeObjectURL(localUrl.current);localUrl.current=null}
  clear();setDuration(null);setSource(next);setError('');setPhase('Prêt');
 }
 function upload(file?:File){
  if(!file||busy.current)return;
  if(file.size>100*1024*1024){setError('La vidéo dépasse la limite locale de 100 Mo.');return}
  if(!file.type.startsWith('video/')&&!/\.(mp4|webm|mov|ogv|ogg|m4v)$/i.test(file.name)){setError('Sélectionnez un fichier vidéo MP4 ou WebM.');return}
  const url=URL.createObjectURL(file);choose({id:'local',label:file.name,url,provenance:'Vidéo personnelle · images-échantillons uniquement envoyées au moteur'});localUrl.current=url;
 }
 async function start(selected=source,count=sampleCount){
  if(busy.current)return;
  if(!['cnn','full'].includes(mode)){setError('Moteur CNN indisponible.');handlers.current.onFinished?.(false);return}
  if(selected.url!==source.url)choose(selected);else clear();
  busy.current=true;stop.current=false;const controller=new AbortController();abortRef.current=controller;const signal=controller.signal;
  setRunning(true);handlers.current.onRunningChange?.(true);setError('');setTargetCount(count);setPhase('Décodage de la vidéo');
  player.current?.pause();
  const decoderVideo=document.createElement('video');decoderVideo.preload='auto';decoderVideo.muted=true;decoderVideo.playsInline=true;
  let success=false;
  try{
   await waitMedia(decoderVideo,'loadedmetadata',signal,()=>{decoderVideo.src=selected.url;decoderVideo.load()});
   if(!Number.isFinite(decoderVideo.duration)||decoderVideo.duration<=0||!decoderVideo.videoWidth||!decoderVideo.videoHeight)throw Error('Durée ou dimensions vidéo invalides.');
   const length=decoderVideo.duration;setDuration(length);
   for(let i=0;i<count&&!stop.current;i++){
    setPrediction(null);setFocused(null);setFrames([]);setFinalBox(undefined);setPhase('Extraction image '+(i+1)+'/'+count);
    const shot=await capture(decoderVideo,(i+.5)*length/count,signal);
    if(stop.current)break;
    const preview=URL.createObjectURL(shot.blob);frameUrls.current.push(preview);
    setCurrent({timestamp:shot.timestamp,preview,width:shot.width,height:shot.height});
    const visible=player.current;if(visible&&visible.readyState>=1){try{visible.currentTime=shot.timestamp}catch{/* visual player is independent */}}
    const form=new FormData();form.append('file',new File([shot.blob],'video-frame-'+String(i+1).padStart(2,'0')+'.jpg',{type:'image/jpeg'}));form.append('steps','10');form.append('threshold','.6');
    setPhase('Classification CNN');
    const response=await fetch('/api/analyze/live',{method:'POST',body:form,signal,headers:workspace?{'X-Workspace-Key':workspace}:{}});
    if(!response.ok||!response.body)throw Error(response.status===429?'Moteur occupé : attendez quelques secondes avant de relancer.':'Analyse indisponible ('+response.status+')');
    const reader=response.body.getReader(),textDecoder=new TextDecoder();
    let buffer='',result:Analysis|undefined;
    const event=async(line:string)=>{
     if(!line.trim())return;aborted(signal);const item=JSON.parse(line);
     if(item.type==='started'){setCurrent({timestamp:shot.timestamp,preview,width:item.width,height:item.height})}
     else if(item.type==='baseline'){setPrediction(item.prediction);setPhase('Exploration REINFORCE')}
     else if(item.type==='frame'){setFrames(old=>[...old,item.frame]);setPhase(actionLabels[String(item.frame.action).toLowerCase()]??item.frame.action);await new Promise<void>(r=>window.setTimeout(r,650))}
     else if(item.type==='complete'){result={...item.analysis,media:{kind:'video',label:selected.label,timestamp_seconds:shot.timestamp}};setPrediction(item.analysis.result.baseline);setFocused(item.analysis.result.focused);setFinalBox(item.analysis.result.final_window);setFrames(item.analysis.result.trajectory);setPhase('Résultat enregistré')}
     else if(item.type==='error')throw Error(item.message??'Erreur moteur');
    };
    try{
     while(true){const {value,done}=await reader.read();if(done)break;buffer+=textDecoder.decode(value,{stream:true});let n;while((n=buffer.indexOf('\n'))!==-1){await event(buffer.slice(0,n));buffer=buffer.slice(n+1)}}
     buffer+=textDecoder.decode();if(buffer.trim())await event(buffer);
    }finally{reader.releaseLock()}
    aborted(signal);if(!result)throw Error('Flux interrompu avant le résultat final.');
    const analysis:Analysis=result;
    setObservations(old=>[...old,{timestamp:shot.timestamp,preview,analysis}]);handlers.current.onResult(analysis);await new Promise<void>(r=>window.setTimeout(r,1400));
   }
   success=!stop.current;setPhase(success?'Échantillonnage terminé':'Analyse arrêtée');if(success)await new Promise<void>(r=>window.setTimeout(r,1300));
  }catch(e){if(mounted.current&&!signal.aborted){setError(e instanceof Error?e.message:String(e));setPhase('Analyse interrompue')}}finally{
   decoderVideo.pause();decoderVideo.removeAttribute('src');decoderVideo.load();
   busy.current=false;abortRef.current=null;if(mounted.current){setRunning(false);handlers.current.onRunningChange?.(false);handlers.current.onFinished?.(success)}
  }
 }
 useEffect(()=>{if(autoStartToken===token.current)return;token.current=autoStartToken;if(autoStartToken>0&&!busy.current){setSampleCount(3);void start(clips[0],3)}},[autoStartToken]);
 function review(o:Observation){
  if(busy.current)return;setCurrent({timestamp:o.timestamp,preview:o.preview,width:o.analysis.width,height:o.analysis.height});
  setPrediction(o.analysis.result.baseline);setFocused(o.analysis.result.focused);setFrames(o.analysis.result.trajectory);setFinalBox(o.analysis.result.final_window);setPhase('Image enregistrée');
  const v=player.current;if(v&&v.readyState>=1){v.pause();v.currentTime=o.timestamp}
 }
 function exportObservations(){
  const data={source:{label:source.label,provenance:source.provenance,author:source.author,license:source.license,license_url:source.licenseUrl,source_url:source.sourceUrl,sha256:source.sha256,duration_seconds:duration},method:'Classification indépendante d’images vidéo échantillonnées uniformément; pas de suivi temporel ni d’analyse continue',frames:observations.map(({timestamp,analysis})=>({timestamp_seconds:timestamp,analysis}))};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='scenefocus-video-observations.json';a.click();window.setTimeout(()=>URL.revokeObjectURL(url),2000);
 }
 const box=finalBox??frames[frames.length-1]?.window_xyxy;
 const region=current&&box&&box.length===4&&box[0]>=0&&box[1]>=0&&box[2]<=current.width&&box[3]<=current.height&&box[2]>box[0]&&box[3]>box[1]?{x:box[0],y:box[1],w:box[2]-box[0],h:box[3]-box[1]}:null;
 const paired=observations.filter(o=>o.analysis.result.focused),agreement=paired.filter(o=>o.analysis.result.focused?.label===o.analysis.result.baseline.label).length;
 return <section className="video-studio" data-testid="video-studio">
  <div className="video-head"><div><h2>Analyse vidéo par échantillonnage</h2><p>Choisissez une séquence de la banque ou importez une vidéo. Le moteur analyse réellement des images extraites à des instants réguliers.</p></div><span className="video-state" aria-live="polite">{running?'● DIRECT · '+phase:phase}</span></div>
  <div className="video-source-grid">
   <div className="video-bank"><h3>Banque de vidéos</h3><p>{realClips.length?realClips.length+' séquences filmées · 3 synthétiques':'Séquences filmées indisponibles dans cette compilation · 3 clips synthétiques'}</p><div className="video-bank-cards">{clips.map(clip=><button type="button" className={'video-card '+(source.id===clip.id?'video-picked':'')} data-testid="video-bank-clip" key={clip.id} disabled={running} aria-pressed={source.id===clip.id} onClick={()=>choose(clip)}>{clip.poster?<img src={clip.poster} alt={clip.label}/>:<span aria-hidden="true" className="video-real-icon">FILM</span>}<span><b>{clip.label}</b><small>{clip.provenance}</small></span><i aria-hidden="true">▶</i></button>)}</div><label className="video-upload">Choisir une vidéo locale <small>MP4, WebM · 100 Mo max. Les vidéos restent sur votre appareil ; seules les images analysées sont transmises.</small><input type="file" accept="video/mp4,video/webm,video/ogg,video/quicktime,.mp4,.webm,.mov,.ogv" disabled={running} onChange={e=>{upload(e.target.files?.[0]);e.target.value=''}}/></label></div>
   <div className="video-player-wrap"><div className="video-panel-title"><h3>{source.label}</h3><span>{duration!==null?duration.toFixed(1)+' s':'—'}</span></div><video data-testid="video-player" ref={player} src={source.url} poster={source.poster} preload="metadata" playsInline controls={!running} onLoadedMetadata={e=>setDuration(Number.isFinite(e.currentTarget.duration)?e.currentTarget.duration:null)} onError={()=>setError('Lecture vidéo indisponible dans ce navigateur. Essayez MP4/H.264 ou WebM.')}/><small>{source.provenance}{source.sourceUrl&&<> · <a style={{color:"var(--video-accent)"}} href={source.sourceUrl} target="_blank" rel="noreferrer">Source</a> · <a style={{color:"var(--video-accent)"}} href={source.licenseUrl} target="_blank" rel="noreferrer">Licence</a></>}</small></div>
   <div className="video-controls"><h3>Paramètres</h3><label>Images à analyser<select aria-label="Nombre d’images vidéo à analyser" disabled={running} value={sampleCount} onChange={e=>setSampleCount(+e.target.value)}>{[3,5,8].map(n=><option key={n} value={n}>{n} images</option>)}</select></label><button data-testid="video-start" disabled={running||!['cnn','full'].includes(mode)} onClick={()=>void start()}>{running?'Analyse en cours…':'▶ Analyser la vidéo'}</button>{running&&<button className="video-secondary" onClick={()=>{stop.current=true;setPhase('Arrêt après l’image en cours')}}>Arrêter après cette image</button>}<div className="video-count"><b data-testid="video-completed">{observations.length}</b> / {targetCount||sampleCount} images</div><progress max={targetCount||sampleCount} value={observations.length}/><p>Analyse image par image, non suivi d’objets en continu. Les clips filmés sont identifiés et sourcés ; les trois clips de secours sont des mouvements de caméra synthétiques.</p></div>
  </div>
  {error&&<p className="video-error" role="alert">{error}</p>}
  <div className="video-workbench"><section><div className="video-panel-title"><h3>Image extraite · entrée CNN</h3><span>{current?current.timestamp.toFixed(2)+' s':'En attente'}</span></div>{current?<div className="video-image"><img src={current.preview} alt="Image réellement extraite de la vidéo"/>{region&&<div className="video-roi" style={{left:100*region.x/current.width+'%',top:100*region.y/current.height+'%',width:100*region.w/current.width+'%',height:100*region.h/current.height+'%'}}/>}</div>:<div className="video-empty">Lancez l’analyse pour extraire la première image.</div>}<div className="video-readout"><b>{prediction?prediction.label:'—'}</b><span>{prediction?pct(prediction.confidence):'Confiance en attente'}</span></div></section>
   <section><div className="video-panel-title"><h3>Région sélectionnée · REINFORCE</h3><span>{region&&current?(current.width/region.w).toFixed(2)+'×':'—'}</span></div>{current&&region?<div className="video-region" data-testid="video-roi" data-window={JSON.stringify(box)} style={{aspectRatio:region.w+'/'+region.h}}><img src={current.preview} alt="Région sélectionnée dans l’image vidéo" style={{width:100*current.width/region.w+'%',left:-100*region.x/region.w+'%',top:-100*region.y/region.h+'%'}}/></div>:<div className="video-empty">La région apparaît avec les décisions réelles.</div>}<div className="video-readout"><b>{focused?focused.label:frames.length?actionLabels[frames[frames.length-1].action.toLowerCase()]??frames[frames.length-1].action:'—'}</b><span>{focused?pct(focused.confidence):'Confiance en attente'}</span></div></section></div>
  {frames.length>0&&<div className="video-events" aria-label="Décisions réelles sur l’image vidéo">{frames.map((f,i)=><span key={i} className={i===frames.length-1?'active':''}>{f.step} · {actionLabels[f.action.toLowerCase()]??f.action}{f.score!=null?' · '+f.score.toFixed(2):''}</span>)}</div>}
  {observations.length>0&&<section className="video-results"><div className="video-panel-title"><div><h3>Observations chronologiques</h3><p>Accord CNN/RL : {paired.length?agreement+'/'+paired.length:'—'} · {observations.filter(o=>o.analysis.reasons.length).length} à vérifier. L’accord ne mesure pas l’exactitude.</p></div><button type="button" className="video-secondary" onClick={exportObservations}>Exporter JSON</button></div><div className="video-table"><table><thead><tr><th>Instant</th><th>Image</th><th>CNN</th><th>REINFORCE</th><th>Latences CNN / RL</th><th>Actions</th><th>Relecture</th></tr></thead><tbody>{observations.map((o,i)=><tr data-testid="video-result-row" key={i}><td>{o.timestamp.toFixed(2)} s</td><td><img src={o.preview} alt={'Image extraite à '+o.timestamp.toFixed(2)+' s'}/></td><td>{o.analysis.result.baseline.label} · {pct(o.analysis.result.baseline.confidence)}</td><td>{o.analysis.result.focused?o.analysis.result.focused.label+' · '+pct(o.analysis.result.focused.confidence):'CNN seul'}</td><td>{milliseconds(o.analysis.result.baseline_ms)} / {milliseconds(o.analysis.result.focused_ms)}</td><td>{o.analysis.result.steps}</td><td><button className="video-secondary" disabled={running} onClick={()=>review(o)}>Revoir</button></td></tr>)}</tbody></table></div></section>}
 </section>
}
