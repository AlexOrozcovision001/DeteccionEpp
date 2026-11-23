import {CLASSES,BASE_CLASS_MAP,decodeNative} from './detection-core.js?v=20.4';

const CACHE='epp-selector-weights-v20';
export function configureRuntime(ort, wasmWorker = false) {
  ort.env.wasm.wasmPaths=globalThis.__EPP_RUNTIME_BASE__ || new URL('../vendor/ort/',import.meta.url).href;
  ort.env.wasm.numThreads=globalThis.crossOriginIsolated?Math.max(1,Math.min(4,globalThis.navigator?.hardwareConcurrency||1)):1;
  ort.env.wasm.proxy=wasmWorker;
}
function adapterInfo(adapter,device) {
  const info=device?.adapterInfo||adapter?.info||{};
  return {...Object.fromEntries(['vendor','architecture','device','description'].map(k=>[k,String(info[k]||'')])),isFallbackAdapter:adapter?.isFallbackAdapter??info.isFallbackAdapter??null};
}
export async function checkedModelBytes(spec,onStatus=()=>{}) {
  const url=new URL(spec.url,document.baseURI).href;
  const key=url.split('?')[0]+'?sha256='+spec.sha256;
  let cache=null,response=null,cacheHit=false;
  try{cache=await caches.open(CACHE);response=await cache.match(key);cacheHit=!!response;}catch(_){}
  if(!response){onStatus(`Descargando componente ${spec.id}…`);response=await fetch(url,{cache:'force-cache'});}
  if(!response.ok)throw Error(`No se pudo cargar ${spec.id}: HTTP ${response.status}.`);
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(!crypto.subtle)throw Error('La verificación del motor requiere HTTPS o localhost.');
  const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');
  if(hash!==spec.sha256){if(cache)await cache.delete(key);throw Error(`El componente ${spec.id} no corresponde a la huella prevista. Vuelva a cargar el motor.`);}
  if(cache&&!cacheHit)try{await cache.put(key,new Response(bytes,{headers:{'Content-Type':'application/octet-stream'}}));}catch(_){}
  return {bytes,cacheHit,verified:true};
}

export class SelectorEngine {
  constructor({ort,models,onStatus=()=>{},provider='auto',graphCapture=true,loadBytes=checkedModelBytes,warmupRuns=3,loadWasmWorkerRuntime=null}={}) {
    this.primaryRuntime=ort||globalThis.ort;this.ort=this.primaryRuntime;this.models=models;this.onStatus=onStatus;
    this.loadWasmWorkerRuntime=loadWasmWorkerRuntime;
    this.requestedProvider=provider;this.requestGraphCapture=graphCapture;
    this.loadBytes=loadBytes;this.warmupRuns=warmupRuns;
    this.sessions=new Map();this.ready=false;this.busy=false;this.loading=null;this.lastRun=null;this.attempts=[];
    this.selection=Object.fromEntries(models.flatMap(m=>Object.values(m.selectedClassMap).map(c=>[c,m.id])));
    if(Object.keys(this.selection).length!==8&&models.length>1)throw Error('La selección del motor no cubre las ocho clases.');
    for(const m of models){if(!/^[a-f0-9]{64}$/.test(m.sha256))throw Error('Falta la huella de un componente.');}
  }
  async init() {
    if(this.ready)return this;if(this.loading)return this.loading;
    this.loading=this.initialize();try{return await this.loading;}finally{this.loading=null;}
  }
  async initialize() {
    const started=performance.now();let adapter=null;
    this.webGpuUnavailableReason = null;
    if (this.requestedProvider !== 'wasm') {
      if (typeof globalThis.navigator?.gpu?.requestAdapter !== 'function') {
        this.webGpuUnavailableReason = 'Este navegador no ofrece WebGPU.';
      } else {
        try {
          adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
          if (!adapter) {
            this.webGpuUnavailableReason = 'El navegador no entregó un adaptador WebGPU. Cierre y vuelva a abrir la página para reintentarlo.';
          }
        } catch (error) {
          this.webGpuUnavailableReason = 'Falló el acceso a WebGPU: ' + String(error?.message || error).slice(0, 500);
        }
      }
    }
    const configs=adapter?[(this.requestGraphCapture?{provider:'webgpu',graph:true}:null),{provider:'webgpu',graph:false},{provider:'wasm',graph:false}].filter(Boolean):[{provider:'wasm',graph:false}];
    if(this.requestedProvider==='webgpu'&&!adapter)throw Error('WebGPU no está disponible en este navegador.');
    if (this.loadWasmWorkerRuntime && this.requestedProvider !== 'webgpu') {
      configs.splice(configs.length - 1, 0, { provider: 'wasm', graph: false, wasmWorker: true });
    }
    let lastError=null;
    for(const config of configs) {
      if(this.requestedProvider==='webgpu'&&config.provider!=='webgpu')continue;
      this.provider=config.provider;this.graphCapture=config.graph;this.loadStats=[];
      this.wasmWorker = Boolean(config.wasmWorker);
      try {
        this.ort = this.wasmWorker ? await this.loadWasmWorkerRuntime() : this.primaryRuntime;
        if (this.wasmWorker && this.ort === this.primaryRuntime) {
          throw Error('No se pudo aislar el runtime WASM del hilo principal.');
        }
        configureRuntime(this.ort, this.wasmWorker);
        if(config.provider==='webgpu')this.ort.env.webgpu.adapter=adapter;
        for(const spec of this.models) {
          const start=performance.now();const loaded=await this.loadBytes(spec,this.onStatus);const downloaded=performance.now();
          this.onStatus(`Inicializando motor · ${config.provider.toUpperCase()}…`);
          const options={executionProviders:[config.provider],graphOptimizationLevel:'all',...(config.graph?{enableGraphCapture:true}:{})};
          const session=await this.ort.InferenceSession.create(loaded.bytes,options);
          this.sessions.set(spec.id,session);
          this.loadStats.push({modelId:spec.id,downloadMs:downloaded-start,initMs:performance.now()-downloaded,cacheHit:loaded.cacheHit,sha256:spec.sha256});
        }
        // Un único buffer GPU de entrada se comparte entre las dos sesiones.
        if(config.provider==='webgpu'&&typeof this.ort.Tensor.fromGpuBuffer==='function') {
          this.gpuDevice=await this.ort.env.webgpu.device;
          const usage=globalThis.GPUBufferUsage;
          if(!this.gpuDevice||!usage)throw Error('No se pudo preparar la entrada GPU.');
          this.gpuBuffer=this.gpuDevice.createBuffer({size:3*640*640*4,usage:usage.STORAGE|usage.COPY_DST|usage.COPY_SRC});
          this.gpuTensor=this.ort.Tensor.fromGpuBuffer(this.gpuBuffer,{dataType:'float32',dims:[1,3,640,640]});
        }
        const warmStart=performance.now(),zero=new Float32Array(3*640*640),cpuTensor=new this.ort.Tensor('float32',zero,[1,3,640,640]);
        try{
          if(this.gpuBuffer)this.gpuDevice.queue.writeBuffer(this.gpuBuffer,0,zero);
          for(const spec of this.models)for(let i=0;i<this.warmupRuns;i++){
            this.onStatus(`Preparando motor · ${spec.id}…`);
            const output=await this.runModel(this.sessions.get(spec.id), zero, cpuTensor);
            try{const t=output[this.sessions.get(spec.id).outputNames[0]];if(t.dims[1]!==4+spec.nativeClasses.length&&t.dims[2]!==4+spec.nativeClasses.length)throw Error('Clases de salida incompatibles.');}
            finally{for(const t of Object.values(output))t.dispose?.();}
            await new Promise(resolve=>setTimeout(resolve,0));
          }
        }finally{cpuTensor.dispose?.();}
        this.warmupMs=performance.now()-warmStart;this.loadMs=performance.now()-started;
        this.adapter=config.provider==='webgpu'?adapterInfo(adapter,this.gpuDevice):null;this.ready=true;return this;
      }catch(error){lastError=error;this.attempts.push({provider:config.provider,graphCapture:config.graph,wasmWorker:this.wasmWorker,error:String(error?.message||error).slice(0,700)});await this.releaseSessions();}
    }
    throw Error('No se pudo cargar el motor completo: '+(lastError?.message||lastError));
  }
  async warmup(){if(!this.ready)await this.init();}
  async runModel(session, input, cpuTensor) {
    // ORT transfiere el buffer al worker. Copiarlo conserva la entrada reutilizable.
    const transferTensor = this.wasmWorker
      ? new this.ort.Tensor('float32', input.slice(), [1, 3, 640, 640])
      : null;
    try {
      return await session.run({ [session.inputNames[0]]: transferTensor ?? this.gpuTensor ?? cpuTensor });
    } finally {
      transferTensor?.dispose();
    }
  }
  async infer(prepared,{confidence=.35,iou=.35,strategy='selector',includeRaw=false,experts=null,prepareForModel=null}={}) {
    if(!this.ready)throw Error('El motor no está cargado.');if(this.busy)throw Error('Ya hay una inferencia en curso.');
    if(!['base','selector'].includes(strategy))throw Error('Estrategia desconocida.');
    this.busy=true;
    try {
      const start=performance.now(),timings=[],raw={},selection=experts||this.selection;let extraPreprocessMs=0;
      const specs=strategy==='base'?this.models.filter(m=>m.id==='base_yolo11s_dataset17'):this.models;
      let uploadMs=0;
      if(this.gpuBuffer){const t=performance.now();this.gpuDevice.queue.writeBuffer(this.gpuBuffer,0,prepared.input);uploadMs=performance.now()-t;}
      let boxes=[];
      for(const [index,spec] of specs.entries()) {
        const current=index>0&&prepareForModel?prepareForModel(spec):prepared;
        if(index>0&&prepareForModel){extraPreprocessMs+=current.preprocessMs;if(this.gpuBuffer){const t=performance.now();this.gpuDevice.queue.writeBuffer(this.gpuBuffer,0,current.input);uploadMs+=performance.now()-t;}}
        const session=this.sessions.get(spec.id),t=performance.now();let output=null;
        try{
          output=await this.runModel(session,current.input,current.tensor);
          const tensor=output[session.outputNames[0]];
          const data=tensor.location==='gpu-buffer'?await tensor.getData():tensor.data;
          const inferenceMs=performance.now()-t,postStart=performance.now();
          const classMap=spec.id==='base_yolo11s_dataset17'?BASE_CLASS_MAP:{0:0,1:1,3:2,6:4,7:5,11:3};
          const decoded=decodeNative({dims:tensor.dims,data},current.transform,spec,{confidence,iou,classMap});
          const picked=strategy==='base'?decoded.boxes:decoded.boxes.filter(b=>selection[b[5]]===spec.id);
          boxes.push(...picked);
          if(includeRaw)raw[spec.id]=decoded.boxes;
          timings.push({modelId:spec.id,inferenceMs,postprocessMs:performance.now()-postStart,nativeDetections:decoded.nativeDetections,selectedDetections:picked.length,candidates:decoded.candidates,padding:current.padding,legacyResize:current.legacyResize});
        }finally{if(output)for(const tensor of Object.values(output))tensor.dispose?.();}
      }
      boxes.sort((a,b)=>b[4]-a[4]);boxes=boxes.slice(0,300);
      const processingMs=performance.now()-start;
      this.lastRun={provider:this.provider,strategy,padding:prepareForModel?'por modelo':prepared.padding,legacyResize:prepareForModel?'por modelo':prepared.legacyResize,sharedPreprocess:!prepareForModel,sharedInputBuffers:true,preparations:prepareForModel?specs.length:1,inputUploadMs:uploadMs,preprocessMs:prepared.preprocessMs+extraPreprocessMs,inferenceMs:timings.reduce((n,m)=>n+m.inferenceMs,0),postprocessMs:timings.reduce((n,m)=>n+m.postprocessMs,0),pipelineMs:prepared.preprocessMs+processingMs,models:timings,graphCaptureRequested:this.graphCapture,gpuInputBinding:!!this.gpuBuffer};
      return {boxes,performance:this.lastRun,...(includeRaw?{perModel:raw}:{})};
    }finally{this.busy=false;}
  }
  describe() {
    return {engine:'EPP Guard · Selector por clase',version:'20.5.0',classes:CLASSES,inputSize:640,provider:this.provider||null,graphCaptureRequested:!!this.graphCapture,gpuInputBinding:!!this.gpuBuffer,wasmThreads:this.ort.env.wasm.numThreads,wasmWorker:!!this.wasmWorker,webGpuUnavailableReason:this.webGpuUnavailableReason||null,adapter:this.adapter||null,models:this.models.map(m=>({id:m.id,sha256:m.sha256,source:m.source,nativeClasses:m.nativeClasses,selectedClassMap:m.selectedClassMap,preprocessing:m.preprocessing||{padding:114,legacyResize:false}})),selection:{...this.selection},preprocess:{RGB:true,normalized:255,sharedBuffers:true,profiles:this.models.map(m=>({modelId:m.id,...(m.preprocessing||{padding:114,legacyResize:false})}))},loadStats:this.loadStats||[],warmupMs:this.warmupMs||0,loadMs:this.loadMs||0,fallbackAttempts:this.attempts};
  }
  async releaseSessions() {
    for(const s of this.sessions.values())try{await s.release();}catch(_){}
    this.sessions.clear();try{this.gpuTensor?.dispose();}catch(_){}try{this.gpuBuffer?.destroy();}catch(_){}
    this.gpuTensor=null;this.gpuBuffer=null;this.gpuDevice=null;this.ready=false;
  }
  async release(){while(this.busy)await new Promise(resolve=>setTimeout(resolve,10));await this.releaseSessions();}
}
