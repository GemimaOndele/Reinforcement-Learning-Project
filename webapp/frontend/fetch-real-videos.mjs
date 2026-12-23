// Build-time import of licensed, real footage. No third-party request from the browser.
import {mkdir,writeFile,rename,rm} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
const sources=[
 {id:'mumbai-street',label:'Rue de Mumbai · Inde',author:'Nicolas Vigier',license:'CC0 1.0',licenseUrl:'https://creativecommons.org/publicdomain/zero/1.0/',sourceUrl:'https://commons.wikimedia.org/wiki/File:Street_in_Mumbai_(video)_01.webm',download:'https://upload.wikimedia.org/wikipedia/commons/b/bc/Street_in_Mumbai_%28video%29_01.webm'},
 {id:'aberffraw-beach',label:'Plage d’Aberffraw · Pays de Galles',author:'gails_pictures (Flickr)',license:'CC BY 2.0',licenseUrl:'https://creativecommons.org/licenses/by/2.0/',sourceUrl:'https://commons.wikimedia.org/wiki/File:Very_windy_beach..webm',download:'https://upload.wikimedia.org/wikipedia/commons/e/ed/Very_windy_beach..webm'},
];
const dest=resolve('public/videos'), catalog=resolve('src/realVideoCatalog.ts');
await mkdir(dest,{recursive:true});
const maxBytes=20*1024*1024;
async function getClip(s){
 const file=resolve(dest,s.id+'.webm'),temp=file+'.partial';
 try{
  const response=await fetch(s.download,{redirect:'error',signal:AbortSignal.timeout(60000),headers:{'User-Agent':'SceneFocusAI/1.0 (academic reproducible demo; https://github.com/GemimaOndele/Reinforcement-Learning-Project)'}});
  if(!response.ok||!response.body)throw Error('HTTP '+response.status);
  if(Number(response.headers.get('content-length'))>maxBytes)throw Error('File exceeds size limit');
  const chunks=[];let total=0;
  for await (const chunk of response.body){total+=chunk.byteLength;if(total>maxBytes)throw Error('File exceeds size limit');chunks.push(Buffer.from(chunk));}
  const bytes=Buffer.concat(chunks);
  if(bytes.length<10000||bytes.subarray(0,4).toString('hex')!=='1a45dfa3')throw Error('Invalid WebM signature');
  await writeFile(temp,bytes);await rename(temp,file);
  const {download,...source}=s;
  return {...source,url:'/videos/'+s.id+'.webm',provenance:'Vidéo réellement filmée · '+s.author+' · '+s.license,sha256:createHash('sha256').update(bytes).digest('hex'),bytes:bytes.length};
 }catch(e){await rm(temp,{force:true});await rm(file,{force:true});console.warn('Optional footage unavailable:',s.id,e.message);return null;}
}
const clips=process.env.SCENEFOCUS_SKIP_REAL_VIDEOS==='1'?[]:(await Promise.all(sources.map(getClip))).filter(Boolean);
await writeFile(catalog,'export default '+JSON.stringify(clips,null,2)+';\n');
await writeFile(resolve(dest,'real-video-provenance.json'),JSON.stringify(clips,null,2)+'\n');
console.log('Real footage available:',clips.map(c=>c.id).join(', ')||'none; synthetic fallback remains available');
if(process.env.SCENEFOCUS_REQUIRE_REAL_VIDEOS==='1'&&clips.length!==sources.length)process.exitCode=1;
