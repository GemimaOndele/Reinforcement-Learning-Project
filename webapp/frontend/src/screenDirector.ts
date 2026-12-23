import {useEffect,useRef,useState} from 'react';
export type SceneFocusTarget={selector:string;label:string};
export function followScene(selector:string,label:string){
 window.dispatchEvent(new CustomEvent<SceneFocusTarget>('scenefocus:follow',{detail:{selector,label}}));
}
export function useScreenDirector(enabled:boolean){
 const last=useRef<SceneFocusTarget|null>(null);
 const [pointer,setPointer]=useState<{x:number;y:number;label:string}|null>(null);
 useEffect(()=>{
  let frame=0,delay=0,highlight:HTMLElement|null=null;
  function clear(){window.cancelAnimationFrame(frame);window.clearTimeout(delay);highlight?.classList.remove('director-target');highlight=null}
  function show(detail:SceneFocusTarget){
   last.current=detail;if(!enabled)return;clear();
   // Let React commit the real event and image dimensions before measuring.
   delay=window.setTimeout(()=>{
    const target=detail.selector.split(',').flatMap(selector=>Array.from(document.querySelectorAll<HTMLElement>(selector.trim()))).find(el=>el.getClientRects().length>0&&el.offsetWidth>0);
    if(!target)return;
    target.classList.add('director-target');highlight=target;
    const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const rect=target.getBoundingClientRect();
    if(rect.top<100||rect.top>window.innerHeight-120 || (rect.height<window.innerHeight-150&&rect.bottom>window.innerHeight-30)||rect.left<0||rect.right>window.innerWidth){
     target.scrollIntoView({behavior:reduced?'auto':'smooth',block:'center',inline:'center'});
    }
    const start=performance.now();
    const update=()=>{
     const r=target.getBoundingClientRect();
     const x=Math.max(16,Math.min(window.innerWidth-22,r.left+r.width*.5));
     const y=Math.max(90,Math.min(window.innerHeight-36,r.top+Math.min(r.height*.5,180)));
     setPointer({x,y,label:detail.label});
     if(!reduced&&performance.now()-start<650)frame=window.requestAnimationFrame(update);
    };update();
   },45);
  }
  const receive=(e:Event)=>show((e as CustomEvent<SceneFocusTarget>).detail);
  window.addEventListener('scenefocus:follow',receive);
  if(enabled&&last.current)show(last.current);else if(!enabled)setPointer(null);
  return()=>{clear();window.removeEventListener('scenefocus:follow',receive)};
 },[enabled]);
 return pointer;
}
