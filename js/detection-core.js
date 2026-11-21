export const CLASSES = ['Person','Hardhat','Safety Vest','Safety Glasses','Gloves','Safety Boots','Regular Glasses','Regular Shoes'];
export const BASE_CLASS_MAP = Object.fromEntries(CLASSES.map((_,i)=>[i,i]));

export function overlap(a,b) {
  const x=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]));
  const y=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
  const intersection=x*y;
  if (!intersection) return 0;
  return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection);
}

export function suppress(boxes,threshold=.35,maxDetections=300,maxCandidates=1200) {
  const result = [];
  const byClass = new Map();
  for (const box of boxes) {
    if (!byClass.has(box[5])) byClass.set(box[5], []);
    byClass.get(box[5]).push(box);
  }
  for (const classId of [...byClass.keys()].sort((a, b) => a - b)) {
    const candidates = byClass.get(classId).sort((a, b) => b[4] - a[4]).slice(0, maxCandidates);
    const suppressed = new Uint8Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      if (suppressed[i]) continue;
      const current = candidates[i];
      result.push(current);
      for (let j = i + 1; j < candidates.length; j++) {
        if (!suppressed[j] && !(overlap(current, candidates[j]) <= threshold)) {
          suppressed[j] = 1;
        }
      }
    }
  }
  return result.sort((a,b)=>b[4]-a[4]).slice(0,maxDetections);
}

export function letterbox(width,height,size=640,crop=null,{legacyResize=false}={}) {
  const region=crop||{x:0,y:0,width,height};
  if (!(width>0&&height>0&&region.width>0&&region.height>0)) throw Error('Dimensiones de imagen inválidas.');
  const scale=Math.min(size/region.width,size/region.height);
  const resizedWidth=legacyResize?region.width*scale:Math.round(region.width*scale);
  const resizedHeight=legacyResize?region.height*scale:Math.round(region.height*scale);
  const padX=legacyResize?(size-resizedWidth)/2:Math.round((size-resizedWidth)/2-.1);
  const padY=legacyResize?(size-resizedHeight)/2:Math.round((size-resizedHeight)/2-.1);
  return {scale,padX,padY,resizedWidth,resizedHeight,crop:{...region},sourceWidth:width,sourceHeight:height,size};
}

export class ImagePreprocessor {
  constructor(ort,size=640) {
    this.size=size;this.count=0;
    this.canvas=typeof OffscreenCanvas==='function'?new OffscreenCanvas(size,size):Object.assign(document.createElement('canvas'),{width:size,height:size});
    this.ctx=this.canvas.getContext('2d',{willReadFrequently:true,alpha:false});
    if (!this.ctx) throw Error('No se pudo preparar el lienzo de inferencia.');
    this.ctx.imageSmoothingEnabled=true;this.ctx.imageSmoothingQuality='low';
    this.input=new Float32Array(3*size*size);
    this.tensor=new ort.Tensor('float32',this.input,[1,3,size,size]);
  }
  prepare(source,width,height,{crop=null,padding=114,legacyResize=false}={}) {
    const start=performance.now(),t=letterbox(width,height,this.size,crop,{legacyResize}),c=this.ctx;
    c.fillStyle=`rgb(${padding},${padding},${padding})`;c.fillRect(0,0,this.size,this.size);
    c.drawImage(source,t.crop.x,t.crop.y,t.crop.width,t.crop.height,t.padX,t.padY,t.resizedWidth,t.resizedHeight);
    const rgba=c.getImageData(0,0,this.size,this.size).data,plane=this.size*this.size;
    for (let i=0,p=0;i<plane;i++,p+=4) {
      this.input[i]=rgba[p]/255;this.input[plane+i]=rgba[p+1]/255;this.input[2*plane+i]=rgba[p+2]/255;
    }
    this.count++;
    return {input:this.input,tensor:this.tensor,transform:t,preprocessMs:performance.now()-start,padding,legacyResize};
  }
  release(){this.tensor.dispose?.();this.canvas.width=0;this.canvas.height=0;}
}

// Fijar el fotograma antes de preparar las entradas de ambos modelos. El video
// puede avanzar mientras se espera la primera inferencia; el lienzo no avanza.
export class FrameSnapshot {
  constructor(){this.canvas=null;this.ctx=null;this.sequence=0;}
  capture(source,width,height){
    if(!this.canvas){this.canvas=typeof OffscreenCanvas==='function'?new OffscreenCanvas(width,height):document.createElement('canvas');this.ctx=this.canvas.getContext('2d',{alpha:false});}
    if(this.canvas.width!==width)this.canvas.width=width;if(this.canvas.height!==height)this.canvas.height=height;
    this.ctx.drawImage(source,0,0,width,height);this.sequence++;return this.canvas;
  }
  release(){if(this.canvas){this.canvas.width=0;this.canvas.height=0;}this.canvas=null;this.ctx=null;}
}

export function decodeNative(tensor,transform,spec,{confidence=.35,iou=.35,classMap=spec.selectedClassMap}={}) {
  const dims=tensor.dims,data=tensor.data,nc=spec.nativeClasses.length;
  if (dims.length!==3||dims[0]!==1||!(dims[1]===nc+4||dims[2]===nc+4)) throw Error(`Salida incompatible de ${spec.id}: ${dims.join('×')}.`);
  const transposed=dims[1]===nc+4,count=transposed?dims[2]:dims[1],attributes=nc+4;
  const attributeStride = transposed ? count : 1;
  const rowStride = transposed ? 1 : attributes;
  const rows=[],{scale,padX,padY,crop,sourceWidth,sourceHeight}=transform;
  for(let i=0;i<count;i++) {
    const offset = i * rowStride;
    let score=-Infinity,nativeClass=-1;
    // Buscar primero entre TODAS las clases nativas, también las NO-*.
    // Filtrar antes de esta búsqueda convertiría ausencias en equipos presentes.
    for(let c=0;c<nc;c++){const s=data[offset+(4+c)*attributeStride];if(s>score){score=s;nativeClass=c;}}
    if(!Number.isFinite(score)||score<confidence)continue;
    const x=data[offset],y=data[offset+attributeStride],w=data[offset+2*attributeStride],h=data[offset+3*attributeStride];
    if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(w)||!Number.isFinite(h)||w<=0||h<=0)continue;
    const b=[Math.max(crop.x,(x-w/2-padX)/scale+crop.x),Math.max(crop.y,(y-h/2-padY)/scale+crop.y),Math.min(sourceWidth,crop.x+crop.width,(x+w/2-padX)/scale+crop.x),Math.min(sourceHeight,crop.y+crop.height,(y+h/2-padY)/scale+crop.y),score,nativeClass];
    if(b[2]>b[0]&&b[3]>b[1])rows.push(b);
  }
  const native=suppress(rows,iou);
  const boxes=native.filter(b=>Object.hasOwn(classMap,b[5])).map(b=>[
    ...b.slice(0,5),classMap[b[5]],{modelId:spec.id,sha256:spec.sha256,nativeClassId:b[5],nativeClassName:spec.nativeClasses[b[5]]}
  ]);
  return {boxes,nativeDetections:native.length,candidates:rows.length};
}
