#!/usr/bin/env node
// Assemble nonoverlapping panel exports in a common results root. This is
// deliberately not a replacement for the individual experiment manifests.
import fs from "node:fs";
import path from "node:path";
import { PANEL_IDS } from "./figures.mjs";
const [out,...inputs]=process.argv.slice(2);
if(!out||!inputs.length)throw new Error("usage: node merge_panels.mjs results/panels.json results/experiment1/panels.json ...");
const root=path.dirname(path.resolve(out));
fs.mkdirSync(root,{recursive:true});
const canonicalRoot=fs.realpathSync(root);
const panels={};
for(const input of inputs){
  const src=JSON.parse(fs.readFileSync(input,"utf8"));
  if(src.schemaVersion!==1||!src.panels||typeof src.panels!=="object")throw new Error(`bad schema: ${input}`);
  for(const [id,p] of Object.entries(src.panels)){
    if(!PANEL_IDS.has(id)||Object.hasOwn(panels,id))throw new Error(`unknown/duplicate panel: ${id}`);
    if(p.kind==="images"){
      for(const tile of p.tiles){
        if(tile.status!=="ok")continue;
        const img=fs.realpathSync(path.resolve(path.dirname(input),tile.path));
        if(!img.startsWith(canonicalRoot+path.sep))throw new Error("tile must be inside results root");
        tile.path=path.relative(canonicalRoot,img).split(path.sep).join("/");
      }
    }
    panels[id]=p;
  }
}
fs.writeFileSync(out,JSON.stringify({schemaVersion:1,panels},null,2)+"\n");
console.log(`Merged ${Object.keys(panels).length} panels; sources remain authoritative.`);
