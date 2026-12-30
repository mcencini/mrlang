#!/usr/bin/env node
// Plan *retrospective* selection from verified ordered readout metadata.
// Does not modify a scanner sequence, infer groups, or establish incoherence.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export function planMasks(groups, R, offset=0){
  if(!Number.isInteger(R)||R<1||!Number.isInteger(offset)||offset<0||offset>=R)
    throw new Error("invalid R/offset");
  if(!Array.isArray(groups)||!groups.length)throw new Error("explicit ordered groups required");
  let total=0;const globalIds=new Set(),groupIds=new Set(),fixed=[],cycled=[];
  groups.forEach((g,i)=>{
    if(typeof g.id!=="string"||!g.id||groupIds.has(g.id)||!Array.isArray(g.readouts)||!g.readouts.length)
      throw new Error("unique group ID and nonempty readouts required");
    groupIds.add(g.id);const residues=new Array(R).fill(0);
    for(const r of g.readouts){
      if(typeof r.id!=="string"||!r.id||globalIds.has(r.id)||!Number.isInteger(r.index)||r.index<0)
        throw new Error("unique original readout IDs and integer indices required");
      globalIds.add(r.id);total++;residues[r.index%R]++;
      if(r.index%R===offset)fixed.push(r.id);
      if(r.index%R===(offset+i)%R)cycled.push(r.id);
    }
    if(!residues[offset]||!residues[(offset+i)%R])
      throw new Error(`group ${g.id} would have no retained readouts; inspect actual indexing`);
  });
  if(!fixed.length||!cycled.length)throw new Error("empty selection");
  const balanced=fixed.length===cycled.length;
  return {
    schemaVersion:1, acquisition:"retrospective mask only", nominal_R:R, start_offset:offset,
    total_readouts:total, fixed:{retained_count:fixed.length,effective_R:total/fixed.length,readout_ids:fixed},
    cycled:{retained_count:cycled.length,effective_R:total/cycled.length,readout_ids:cycled},
    equal_retained_count:balanced,
    warning:balanced?"Test actual PSF/conditioning and transient-model consistency; equal counts do not guarantee incoherence."
      :"Unequal counts. Do not compare mask quality until the retained counts are matched.",
  };
}
function main(){
  const [input,R,offset,out]=process.argv.slice(2);
  if(!out)throw new Error("usage: node mask_plan.mjs ordered-groups.json R offset output.json");
  const src=JSON.parse(fs.readFileSync(input,"utf8"));
  if(typeof src.acquisition_id!=="string"||!src.acquisition_id.trim()||typeof src.metadata_sha256!=="string"||!src.metadata_sha256.trim())
    throw new Error("acquisition ID and metadata hash required");
  const result=planMasks(src.groups,Number(R),Number(offset));
  result.acquisition_id=src.acquisition_id;result.metadata_sha256=src.metadata_sha256;
  fs.mkdirSync(path.dirname(out),{recursive:true});
  fs.writeFileSync(out,JSON.stringify(result,null,2)+"\n");
  if(!result.equal_retained_count) process.exitCode=2;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))main();
