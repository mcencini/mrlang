import assert from "node:assert/strict";
import { renderAll } from "./render.mjs";
import { FIGURES } from "./figures.mjs";
import { assemble } from "./assemble_encoding.mjs";
import { planMasks } from "./mask_plan.mjs";

const st=renderAll();
assert.equal(Object.keys(st).length,17);
assert.ok(st.fig01.includes("MapBoundary.lean"));
assert.ok(!st.fig01.includes("DATA REQUIRED"));
assert.ok(st.fig06.includes("Toy mask only"));
assert.ok(st.fig06.includes("DATA REQUIRED"));
assert.equal(FIGURES.length,17);
assert.throws(()=>renderAll({strict:true,only:["fig02"]}),/missing required/);
assert.ok(renderAll({strict:true,only:["fig01"]}).fig01.startsWith("<svg"));

// Synthetic test fixtures never stand in for scientific measurements.
const prov={dataset:"fixture",revision:"test",configuration:"test",source:"unit test",scope:"fixture"};
const bars={kind:"bars",provenance:prov,metrics:[
  {label:"Runtime",unit:"ms",values:[
    {label:"eager",status:"ok",value:2},{label:"fused",status:"ok",value:1},
    {label:"failure",status:"oom",reason:"synthetic fixture"}]}
]};
const result=renderAll({data:{schemaVersion:1,panels:{"2B":bars}},only:["fig02"]});
assert.ok(result.fig02.includes("oom"));
assert.throws(()=>renderAll({data:{panels:{"2B":{...bars,provenance:{...prov,scope:"development"}}}},strict:true,only:["fig02"]}),/cannot be a final/);
assert.throws(()=>renderAll({data:{panels:{"2B":{...bars,provenance:{...prov,scope:"public-reference",stand_in:true}}}},strict:true,only:["fig02"]}),/cannot be a final/);
assert.throws(()=>renderAll({data:{panels:{"2B":{...bars,provenance:{}}}},only:["fig02"]}),/provenance/);
assert.throws(()=>renderAll({data:{panels:{"bogus":bars}}}),/unknown panel/);
const xy={kind:"xy",provenance:prov,xLabel:"Time (ms)",yLabel:"Error",series:[{label:"fixture",points:[
  {x:1,y:.3,status:"ok"},{x:2,y:.2,status:"ok"},{status:"failed",reason:"fixture"}
]}]};
assert.ok(renderAll({data:{panels:{"2D":xy}},only:["fig02"]}).fig02.includes("non-ok point"));
assert.throws(()=>renderAll({data:{panels:{"2D":{...xy,yScale:"log",series:[{label:"x",points:[{x:1,y:0,status:"ok"}]}]}}},only:["fig02"]}),/nonpositive/);
const rows=["torch","mr-factors","mr-composed"].map((backend,i)=>({
  case:"unit fixture",revision:"test",scope:"development",input_sha256:"test",
  configuration:{device:"cpu",operator:"normal",rtol:.01},status:"ok",backend,
  evaluation_ms:[i+1,i+2,i+3],relative_l2:.001,host_rss_peak_bytes:2**20,
}));
const assembled=assemble(rows);
assert.ok(renderAll({data:assembled,only:["fig02"]}).fig02.includes("Median operator time"));
assert.throws(()=>assemble(rows.map((r,i)=>i===1?{...r,input_sha256:"mismatch"}:r)),/unmatched/);
assert.throws(()=>assemble(rows.map((r,i)=>i===1?{...r,relative_l2:1}:r)),/invalid successful/);
const groups=Array.from({length:8},(_,g)=>({id:String(g),readouts:Array.from({length:8},(_,i)=>({id:`${g}/${i}`,index:i}))}));
const masks=planMasks(groups,4);
assert.equal(masks.fixed.effective_R,4);
assert.equal(masks.cycled.effective_R,4);
assert.ok(masks.cycled.readout_ids.includes("1/1"));
assert.ok(!masks.fixed.readout_ids.includes("1/1"));
assert.throws(()=>planMasks([{id:"a",readouts:[{id:"a",index:0}]},{id:"b",readouts:[{id:"b",index:0}]}],4),/no retained/);
console.log("Passed renderer, provenance, fail-closed, and matched adapter checks.");
