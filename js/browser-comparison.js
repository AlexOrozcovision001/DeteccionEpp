import{SelectorEngine}from'./selector-engine.js';
import{ImagePreprocessor}from'./detection-core.js';
import{makeZip,csvCell}from'./image-bank.js?v=20.2';
const $=id=>document.getElementById(id);
const CASES=[{id:'yolo11s_negro',label:'YOLO11s · preparación anterior',strategy:'base',padding:0,legacyResize:true},{id:'yolo11s_alineado',label:'YOLO11s · gris 114',strategy:'base',padding:114,legacyResize:false},{id:'selector_alineado',label:'Selector por clase · gris 114',strategy:'selector',padding:114,legacyResize:false},{id:'selector_por_modelo',label:'Motor final · preparación por modelo',strategy:'selector',padding:0,legacyResize:true,perModelPreprocessing:true}];
let files=[],engine=null,preprocessor=null,results=[],configuration=null,busy=false,cancelled=false;
const quant=(a,q)=>{const x=[...a].sort((a,b)=>a-b),p=(x.length-1)*q,i=Math.floor(p);return x[i]+(x[Math.min(i+1,x.length-1)]-x[i])*(p-i)};
function render(){const target=$('summary');target.replaceChildren();for(const c of CASES){const rows=results.filter(r=>r.condition===c.id&&r.status!=='error'),a=rows.map(r=>r.performance.pipelineMs);const tr=document.createElement('tr');for(const value of[c.label,a.length,a.length?(a.reduce((n,x)=>n+x,0)/a.length).toFixed(1):'—',a.length?quant(a,.5).toFixed(1):'—',a.length?quant(a,.95).toFixed(1):'—']){const td=document.createElement('td');td.textContent=value;tr.append(td)}target.append(tr)}}
$('images').onchange=e=>{files=[...e.target.files].filter(f=>/\.(jpe?g|png|webp|bmp)$/i.test(f.name)).slice(0,500);$('run').disabled=!files.length;$('status').textContent=`${files.length} imágenes seleccionadas.`};
$('cancel').onclick=()=>{cancelled=true;$('cancel').disabled=true;$('status').textContent='La comparación se detendrá al terminar la inferencia en curso.'};
$('run').onclick=async()=>{
 if(busy||!files.length)return;busy=true;cancelled=false;results=[];configuration=null;
 const activeCases=$('finalOnly').checked?CASES.filter(c=>c.perModelPreprocessing):CASES;
 for(const id of['run','images','provider','graph','finalOnly'])$(id).disabled=true;$('cancel').disabled=false;$('download').disabled=true;$('progress').value=0;$('progress').max=files.length*activeCases.length;
 try{
  if(engine){await engine.release();engine=null;}preprocessor?.release();preprocessor=null;
  const metadata=await fetch('models/selector_epp/metadata.json').then(r=>{if(!r.ok)throw Error('No se pudo leer la configuración.');return r.json()});
  engine=new SelectorEngine({ort,models:metadata.models,provider:$('provider').value,graphCapture:$('graph').checked,onStatus:t=>$('status').textContent=t});
  await engine.init();preprocessor=new ImagePreprocessor(ort,640);
  configuration={...engine.describe(),cases:activeCases,confidence:.35,iou:.35,roi:null,temporalTracking:false,userAgent:navigator.userAgent,crossOriginIsolated,startedAt:new Date().toISOString(),selectedFiles:files.length,jsHeapAtStart:performance.memory?.usedJSHeapSize??null};
  for(const[index,file]of files.entries()){
   if(cancelled)break;let image=null;
   try{
    if(file.size>40*1024*1024)throw Error('Archivo mayor de 40 MB.');
    image=await createImageBitmap(file);if(image.width*image.height>24000000)throw Error('Imagen mayor de 24 megapíxeles.');
    const digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());const sha256=[...new Uint8Array(digest)].map(v=>v.toString(16).padStart(2,'0')).join('');
    for(const condition of activeCases){
     if(cancelled)break;$('status').textContent=`${index+1}/${files.length} · ${file.name} · ${condition.label}`;
     const prepared=preprocessor.prepare(image,image.width,image.height,condition);
     const prepareForModel=condition.perModelPreprocessing?(spec=>preprocessor.prepare(image,image.width,image.height,spec.preprocessing)):null;
     const data=await engine.infer(prepared,{strategy:condition.strategy,confidence:.35,iou:.35,includeRaw:condition.strategy==='selector',prepareForModel});
     const convert=b=>({classId:b[5],className:metadata.classes[b[5]],confidence:b[4],box:b.slice(0,4),sourceModel:b[6].modelId,modelSha256:b[6].sha256});
     results.push({file:file.name,sha256,condition:condition.id,width:image.width,height:image.height,status:data.boxes.length?'detectada':'sin_detecciones',detections:data.boxes.map(convert),performance:data.performance,...(data.perModel?{perModel:Object.fromEntries(Object.entries(data.perModel).map(([id,rows])=>[id,rows.map(convert)]))}:{}),jsHeapUsed:performance.memory?.usedJSHeapSize??null});
     $('progress').value=results.length;render();await new Promise(r=>setTimeout(r,0));
    }
   }catch(error){results.push({file:file.name,status:'error',error:String(error.message||error)});cancelled=true;throw error;}
   finally{image?.close();}
  }
  $('status').textContent=`${cancelled?'Prueba detenida':'Comparación terminada'}. ${results.length} resultados conservados. Backend: ${engine.provider.toUpperCase()}.`;
 }catch(error){$('status').textContent='Se detuvo la prueba: '+String(error.message||error);}
 finally{busy=false;for(const id of['run','images','provider','graph','finalOnly'])$(id).disabled=false;$('cancel').disabled=true;$('download').disabled=!results.length;render();}
};
$('download').onclick=async()=>{
 const documentData={configuration,cancelled,results,finishedAt:new Date().toISOString()};
 const rows=[['archivo','condicion','estado','pipeline_ms','inferencia_ms','preproceso_ms','postproceso_ms','detecciones','sha256_imagen'],...results.map(r=>[r.file,r.condition,r.status,r.performance?.pipelineMs,r.performance?.inferenceMs,r.performance?.preprocessMs,r.performance?.postprocessMs,r.detections?.length,r.sha256])];
 const csv='\ufeff'+rows.map(r=>r.map(csvCell).join(',')).join('\r\n');
 const zip=await makeZip([{name:'comparacion_navegador.json',blob:new Blob([JSON.stringify(documentData,null,2)],{type:'application/json'})},{name:'tiempos_navegador.csv',blob:new Blob([csv],{type:'text/csv'})}]);
 const url=URL.createObjectURL(zip),a=document.createElement('a');a.href=url;a.download='Comparacion_navegador_EPP.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);
};
window.addEventListener('beforeunload',()=>{engine?.release();preprocessor?.release()});render();
