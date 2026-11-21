import test from 'node:test';import assert from 'node:assert/strict';
import {letterbox,decodeNative,suppress,CLASSES,FrameSnapshot} from '../js/detection-core.js';
import {SelectorEngine} from '../js/selector-engine.js';
const sha='a'.repeat(64),models=[{id:'base_yolo11s_dataset17',sha256:sha,nativeClasses:CLASSES,selectedClassMap:{0:0,3:3,4:4,5:5,6:6,7:7}},{id:'buildvision_v03',sha256:'b'.repeat(64),nativeClasses:['person','hardhat','no-hardhat','safety vest','no-safety vest','no-mask','gloves','safety shoes','excavator','wheel loader','dump truck','goggles','no-goggles','no-gloves'],selectedClassMap:{1:1,3:2}}];
function output(nc,cls,score=.9){const data=new Float32Array(nc+4);data.set([320,320,100,100]);data[4+cls]=score;return{dims:[1,nc+4,1],data,dispose(){}};}
test('letterbox preserva contexto completo, redondea y revierte a píxeles originales',()=>{
 const t=letterbox(1280,640),o=output(8,1);o.data.set([100,205,100,50]);
 const b=decodeNative(o,t,models[0],{classMap:{1:1}}).boxes[0];assert.deepEqual(b.slice(0,4),[100,40,300,140]);assert.equal(t.padY,160);
 const odd=letterbox(1000,601);assert.equal(odd.resizedHeight,385);assert.equal(odd.padY,127);
});
test('NO-Hardhat con mayor puntuación no se convierte en casco',()=>{
 const o=output(14,2,.95);o.data[5]=.9;
 const r=decodeNative(o,letterbox(640,640),models[1]);assert.equal(r.nativeDetections,1);assert.equal(r.boxes.length,0);
});
test('supresión uno a uno conserva clases distintas y procedencia de etiquetas',()=>{
 const b=[0,0,100,100,.9,1],c=[...b];c[4]=.8;const d=[...c];d[5]=4;assert.equal(suppress([b,c,d]).length,2);
 const r=decodeNative(output(14,3),letterbox(640,640),models[1]);assert.equal(r.boxes[0][5],2);assert.equal(r.boxes[0][6].nativeClassName,'safety vest');
});

test('la supresión conserva el orden anterior con empates, clases y límites de candidatos', () => {
  const boxes = Array.from({ length: 1500 }, (_, i) => {
    const x = i % 37 * 7;
    const y = i % 29 * 9;
    return [x, y, x + 60, y + 80, i % 10 / 10, i % 3];
  });
  for (const threshold of [0, 0.35, 1]) {
    const expected = [];
    for (const classId of [0, 1, 2]) {
      let candidates = boxes.filter(box => box[5] === classId)
        .sort((a, b) => b[4] - a[4]).slice(0, 100);
      while (candidates.length) {
        const current = candidates.shift();
        expected.push(current);
        candidates = candidates.filter(box => {
          const width = Math.max(0, Math.min(current[2], box[2]) - Math.max(current[0], box[0]));
          const height = Math.max(0, Math.min(current[3], box[3]) - Math.max(current[1], box[1]));
          const intersection = width * height;
          return intersection / (9600 - intersection) <= threshold;
        });
      }
    }
    expected.sort((a, b) => b[4] - a[4]);
    assert.deepEqual(suppress(boxes, threshold, 25, 100), expected.slice(0, 25));
  }
});

test('la decodificación produce las mismas cajas con atributos por fila o por plano', () => {
  const count = 3;
  const attributes = CLASSES.length + 4;
  const rows = new Float32Array(count * attributes);
  for (let i = 0; i < count; i++) {
    rows.set([100 + i * 150, 200, 60, 80], i * attributes);
    rows[i * attributes + 4 + i] = 0.9;
  }
  const planes = new Float32Array(rows.length);
  for (let row = 0; row < count; row++) {
    for (let attribute = 0; attribute < attributes; attribute++) {
      planes[attribute * count + row] = rows[row * attributes + attribute];
    }
  }
  const options = { classMap: { 0: 0, 1: 1, 2: 2 } };
  const transform = letterbox(640, 480);
  const expected = decodeNative({ dims: [1, count, attributes], data: rows }, transform, models[0], options);
  assert.equal(expected.boxes.length, 3);
  assert.deepEqual(
    decodeNative({ dims: [1, attributes, count], data: planes }, transform, models[0], options),
    expected
  );
});
function runtime({failSecond=false,delay=0}={}) {
 let created=0,released=0;const inputs=[];
 class Tensor{constructor(type,data,dims){this.data=data;this.dims=dims;}dispose(){}}
 const ort={env:{wasm:{},webgpu:{}},Tensor,InferenceSession:{async create(){const i=created++;if(failSecond&&i===1)throw Error('Falló componente 2');return{inputNames:['images'],outputNames:['output0'],async run(feeds){inputs.push(feeds.images);if(delay)await new Promise(r=>setTimeout(r,delay));return{output0:output(i===0?8:14,i===0?0:3)}},async release(){released++;}};}}};
 return {ort,inputs,get created(){return created},get released(){return released}};
}
const bytes=async()=>({bytes:new Uint8Array([1]),cacheHit:false});
test('segunda preparación espera el consumo de la primera entrada y reutiliza el tensor',async()=>{
 const mock=runtime(),engine=new SelectorEngine({ort:mock.ort,models,provider:'wasm',loadBytes:bytes,warmupRuns:0});await engine.init();
 const shared=new Float32Array([1]),tensor={data:shared},observed=[];
 for(const [id,s] of engine.sessions){const original=s.run;s.run=async feeds=>{observed.push([id,feeds.images.data[0]]);await new Promise(r=>setTimeout(r,5));assert.equal(feeds.images.data[0],id===models[0].id?1:2);return original(feeds);};}
 let preparations=0;const p={tensor,input:shared,transform:letterbox(640,640),padding:0,legacyResize:true,preprocessMs:1};
 const r=await engine.infer(p,{prepareForModel:spec=>{assert.equal(observed.length,1);assert.equal(spec.id,models[1].id);shared[0]=2;preparations++;return {...p,padding:114,legacyResize:false};}});
 assert.equal(preparations,1);assert.deepEqual(observed.map(x=>x[1]),[1,2]);assert.equal(mock.inputs[0],mock.inputs[1]);assert.equal(r.performance.preparations,2);assert.equal(r.performance.sharedPreprocess,false);await engine.release();
});
test('captura un fotograma estable aunque avance la fuente de video',()=>{
 const previous=globalThis.OffscreenCanvas;
 globalThis.OffscreenCanvas=class{constructor(w,h){this.width=w;this.height=h;}getContext(){return{drawImage:source=>{this.frame=source.frame}};}};
 try{const source={frame:1},snapshot=new FrameSnapshot(),captured=snapshot.capture(source,1280,720);source.frame=2;assert.equal(captured.frame,1);assert.equal(snapshot.sequence,1);assert.equal(snapshot.capture(source,1280,720),captured);assert.equal(captured.frame,2);snapshot.release();assert.equal(captured.width,0);}finally{if(previous===undefined)delete globalThis.OffscreenCanvas;else globalThis.OffscreenCanvas=previous;}
});
test('sesiones cargadas una vez, entrada compartida y una sola salida con dos orígenes',async()=>{
 const mock=runtime(),engine=new SelectorEngine({ort:mock.ort,models,provider:'wasm',loadBytes:bytes,warmupRuns:0});await engine.init();await engine.init();assert.equal(mock.created,2);
 const tensor={id:1},prepared={tensor,input:new Float32Array(1),transform:letterbox(640,640),padding:114,preprocessMs:1};
 const result=await engine.infer(prepared);assert.equal(result.boxes.length,2);assert.deepEqual(result.boxes.map(b=>b[5]),[0,2]);assert.equal(mock.inputs[0],mock.inputs[1]);assert.equal(result.performance.sharedPreprocess,true);await engine.release();assert.equal(mock.released,2);
});
test('carga incompleta libera la sesión parcial y no anuncia motor listo',async()=>{
 const mock=runtime({failSecond:true}),engine=new SelectorEngine({ort:mock.ort,models,provider:'wasm',loadBytes:bytes,warmupRuns:0});await assert.rejects(engine.init(),/completo/);assert.equal(engine.ready,false);assert.equal(mock.released,1);assert.equal(engine.sessions.size,0);
});
test('bloqueo de inferencia evita solapamiento de entradas y se restablece al terminar',async()=>{
 const mock=runtime({delay:10}),engine=new SelectorEngine({ort:mock.ort,models,provider:'wasm',loadBytes:bytes,warmupRuns:0});await engine.init();const p={tensor:{},input:[],transform:letterbox(640,640),preprocessMs:0};const first=engine.infer(p);await assert.rejects(engine.infer(p),/curso/);await first;assert.equal(engine.busy,false);await engine.release();
});

test('el respaldo WASM transfiere copias y conserva la entrada de ambos modelos', async () => {
  const primary = runtime();
  const worker = runtime();
  const engine = new SelectorEngine({
    ort: primary.ort, models, provider: 'wasm', loadBytes: bytes,
    loadWasmWorkerRuntime: async () => worker.ort
  });
  await engine.init();
  assert.equal(engine.describe().wasmWorker, true);
  assert.equal(primary.created, 0);
  assert.equal(worker.ort.env.wasm.proxy, true);

  const input = new Float32Array(3 * 640 * 640);
  input[0] = 0.5;
  for (const session of engine.sessions.values()) {
    const run = session.run;
    session.run = feeds => {
      const buffer = feeds.images.data.buffer;
      assert.equal(feeds.images.data[0], 0.5);
      const result = run(feeds);
      structuredClone(buffer, { transfer: [buffer] });
      return result;
    };
  }
  const prepared = { input, transform: letterbox(640, 640), padding: 114, preprocessMs: 1 };
  assert.equal((await engine.infer(prepared)).boxes.length, 2);
  assert.equal(input[0], 0.5);
  await engine.release();
});

test('si el worker WASM falla, arranca los dos modelos con el runtime principal', async () => {
  const primary = runtime();
  const worker = runtime({ failSecond: true });
  const engine = new SelectorEngine({
    ort: primary.ort, models, provider: 'wasm', loadBytes: bytes, warmupRuns: 0,
    loadWasmWorkerRuntime: async () => worker.ort
  });
  await engine.init();
  assert.equal(worker.released, 1);
  assert.equal(primary.created, 2);
  assert.equal(engine.describe().wasmWorker, false);
  assert.equal(engine.describe().fallbackAttempts[0].wasmWorker, true);
  await engine.release();
});
