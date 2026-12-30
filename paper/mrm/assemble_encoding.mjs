#!/usr/bin/env node
// Convert one independently measured, matched development case to the
// Fig 2B/2D plot contract. Not the #412 scorer; no fresh cases are drawn.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const median = xs => {
  const a=[...xs].sort((x,y)=>x-y), n=a.length;
  return n%2?a[(n-1)/2]:(a[n/2-1]+a[n/2])/2;
};
const labels={"torch":"PyTorch eager","mr-factors":"MRLang factors","mr-composed":"MRLang composed"};
const statuses=new Set(["ok","oom","unsupported","incorrect","nonconverged","missing","failed"]);
function validNumber(x){return typeof x==="number"&&Number.isFinite(x)&&x>=0;}

export function assemble(rows) {
  if(!Array.isArray(rows)||rows.length!==3)throw new Error("require three records, one per expected backend");
  const first=rows[0], fields=["case","revision","scope","input_sha256"];
  if(first.scope!=="development")throw new Error("only development data are accepted by this adapter");
  const cmp=JSON.stringify(first.configuration);
  if(!first.input_sha256||!first.revision||!first.case)throw new Error("missing provenance");
  const seen=new Set();
  for(const r of rows){
    if(fields.some(k=>r[k]!==first[k])||JSON.stringify(r.configuration)!==cmp)throw new Error("unmatched case or configuration");
    if(!labels[r.backend]||seen.has(r.backend)||!statuses.has(r.status))throw new Error("unexpected backend/status");
    seen.add(r.backend);
    if(r.status!=="ok"){
      if(typeof r.reason!=="string"||!r.reason.trim())throw new Error("missing failure reason");
    }else{
      if(!Array.isArray(r.evaluation_ms)||r.evaluation_ms.length<3||r.evaluation_ms.some(x=>!validNumber(x)||x===0)
         ||!validNumber(r.relative_l2)||r.relative_l2>r.configuration.rtol)throw new Error("invalid successful measurement");
    }
  }
  const ordered=Object.keys(labels).map(b=>rows.find(r=>r.backend===b));
  const dev=first.configuration.device;
  const memoryField=dev.startsWith("cuda")?"device_peak_allocated_bytes":"host_rss_peak_bytes";
  const memoryLabel=dev.startsWith("cuda")?"Peak PyTorch allocated":"Peak process RSS";
  const toBar=(r,field,scale=1)=>{
    const base={label:labels[r.backend],family:r.backend==="torch"?"reference":"MRLang",status:r.status};
    if(r.status!=="ok")return {...base,reason:r.reason};
    const v=field==="timing"?median(r.evaluation_ms):r[field];
    if(!validNumber(v))return {...base,status:"missing",reason:field+" was not measured"};
    return {...base,value:v/scale,...(field==="timing"?{lo:Math.min(...r.evaluation_ms),hi:Math.max(...r.evaluation_ms)}:{})};
  };
  const provenance={dataset:"Synthetic Cartesian diagnostic",revision:first.revision,
    configuration:`${first.case}; ${dev}; ${first.configuration.operator}`,source:"collect_encoding.py JSON rows",scope:"development"};
  const series=ordered.map(r=>({label:labels[r.backend],points:[r.status==="ok"?
    {x:median(r.evaluation_ms),y:r.relative_l2,status:"ok"}:{status:r.status,reason:r.reason}]}));
  return {schemaVersion:1,panels:{
    "2B":{kind:"bars",provenance,metrics:[
      {label:"Median operator time (range)",unit:"ms",values:ordered.map(r=>toBar(r,"timing"))},
      {label:memoryLabel,unit:"MiB",values:ordered.map(r=>toBar(r,memoryField,2**20))}
    ]},
    "2D":{kind:"xy",provenance,xLabel:"Median time (ms)",yLabel:"Relative L2 difference",series,connect:false},
  }};
}
function main(){
  const [out,...inputs]=process.argv.slice(2);
  if(!out||inputs.length!==3)throw new Error("usage: node assemble_encoding.mjs panels.json torch.json factors.json composed.json");
  const rows=inputs.map(p=>JSON.parse(fs.readFileSync(p,"utf8")));
  const data=assemble(rows);
  fs.mkdirSync(path.dirname(out),{recursive:true});
  fs.writeFileSync(out,JSON.stringify(data,null,2)+"\n");
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))main();
