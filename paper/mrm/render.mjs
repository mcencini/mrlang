#!/usr/bin/env node
// Dependency-free SVG storyboard and data renderer. Node >= 20.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FIGURES, PANEL_IDS } from "./figures.mjs";

const C = { ink: "#172A38", muted: "#536777", light: "#D6E4EA",
  mr: "#176B87", reference: "#9E521C", green: "#31816D", pale: "#E9F3F4",
  white: "#FFFFFF", warning: "#A05B16" };
const COLORS = [C.mr, C.reference, C.green, "#8068A1", "#52616B", "#BD7C9B"];
const MAX = 1e15;
const escape = s => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const text = (x, y, s, size = 13, weight = 400, color = C.ink, align = "start") =>
  `<text x="${x}" y="${y}" font-family="Arial, Helvetica, sans-serif" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${align}">${escape(s)}</text>`;
const line = (x1,y1,x2,y2,stroke=C.muted,width=1,dash="") =>
  `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
const rect = (x,y,w,h,fill=C.white,stroke=C.light,r=5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`;
const circle = (x,y,r,fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
const group = (x,y,s) => `<g transform="translate(${x} ${y})">${s}</g>`;
function wrap(s, width, size=13) {
  const max = Math.max(8, Math.floor(width / (size*.53)));
  const rows=[]; let row="";
  for(const w of String(s).split(/\s+/)) {
    if(row && row.length + w.length + 1 > max) { rows.push(row); row=""; }
    // Break unusually long labels rather than clipping.
    let word=w;
    while(word.length>max){ if(row){rows.push(row);row="";} rows.push(word.slice(0,max));word=word.slice(max);}
    row += (row ? " " : "") + word;
  }
  if(row) rows.push(row);
  return rows;
}
function para(x,y,s,w,size=13,color=C.ink,weight=400, maxLines=Infinity) {
  const rows=wrap(s,w,size);
  if(rows.length > maxLines) throw new Error(`label too long for panel: ${s}`);
  return rows.map((r,i)=>text(x,y+i*(size+3),r,size,weight,color)).join("");
}
function arrow(x1,y1,x2,y2) {
  const a=Math.atan2(y2-y1,x2-x1), l=7;
  return line(x1,y1,x2,y2,C.muted,1.3)+
    `<path d="M${x2},${y2} L${x2-l*Math.cos(a-.5)},${y2-l*Math.sin(a-.5)} L${x2-l*Math.cos(a+.5)},${y2-l*Math.sin(a+.5)} Z" fill="${C.muted}"/>`;
}
function box(x,y,w,h,label,fill=C.pale) {
  const rows=wrap(label,w-12,13), base=y+h/2-(rows.length-1)*8+4;
  return rect(x,y,w,h,fill,C.light,5)+rows.map((r,j)=>text(x+w/2,base+16*j,r,13,600,C.ink,"middle")).join("");
}
function stack(steps) {
  return steps.map((s,i)=>box(20,6+i*45,292,32,s,i===steps.length-1?C.pale:C.white)
    +(i<steps.length-1?arrow(166,38+i*45,166,51+i*45):"")).join("");
}
function schematic(name,w) {
  // Schematic coordinates are fixed at a half-panel wide. They describe the
  // algorithm, NOT measured times, actual allocations or scan geometry.
  switch(name) {
    case "objective": return text(14,22,"minₓ  ½ ‖PFCx − y‖²₂ + λ‖Wx‖₁",17,600)
      + text(14,42,"x: image    C: coils    F: Fourier    P: sampling",11,400,C.muted)
      +rect(8,56,315,108,"#F7FAFC",C.light)
      +["A = P @ F @ C","prior = mr.priors.Wavelet(axes, λ)","x = mr.fista(A.N, A.H(y), prior)"].map((s,i)=>
        `<text x="20" y="${82+i*26}" font-family="monospace" font-size="12" fill="${C.ink}">${escape(s)}</text>`).join("")
      +para(14,188,"The physical model and solver remain user choices.",300,13,C.muted);
    case "fusion": return text(12,18,"Operator-by-operator",13,600)
      +box(10,30,58,33,"C")+box(136,30,58,33,"F")+box(260,30,56,33,"P")
      +arrow(69,46,134,46)+arrow(195,46,258,46)
      +text(102,80,"coil images",11,400,C.muted,"middle")+text(228,80,"k-space",11,400,C.muted,"middle")
      +line(12,96,318,96,C.light)+text(12,115,"Compiled route (example)",13,600)
      +box(10,128,100,40,"load Cx")+arrow(111,148,125,148)
      +box(126,128,83,40,"FFT")+arrow(209,148,222,148)
      +box(223,128,95,40,"store P")
      +para(12,190,"Map multiplication can be fused at load; fast transforms remain library calls. Inspect the realized plan.",302,12,C.muted);
    case "memory": return text(12,18,"Same operator, two admissible executions",13,600)
      +text(12,42,"Room for all coils",12)+rect(12,51,306,26,C.pale,C.mr)
      +text(165,69,"one coil bank",12,600,C.ink,"middle")
      +text(12,104,"Tight workspace budget",12)
      +[0,1,2,3].map(i=>rect(12+i*78,114,72,26,i===0?C.pale:"#F7FAFC",C.light)
        +text(48+i*78,132,`slab ${i+1}`,11,400,C.ink,"middle")).join("")
      +arrow(49,145,49,164)+box(12,165,306,34,"Reuse workspace; accumulate output")
      +text(12,219,"Illustrative slabs, not measured allocations.",11,400,C.muted);
    case "proof": return text(12,18,"Exact finite-tensor semantics",13,600)
      +text(12,45,"u(v,a) = Σᵦ W(v,a,b)x(v,b)",13)
      +text(12,66,"z(q,a) = Σᵥ T(q,v)u(v,a)",13)
      +arrow(166,75,166,93)
      +rect(9,94,314,40,C.pale,C.mr)
      +text(166,119,"z(q,a) = Σᵥ Σᵦ T(q,v)W(v,a,b)x(v,b)",12,600,C.ink,"middle")
      +para(12,152,"Lean: MapBoundary.lean, StridedMaps.lean. Conditional on legal dimensions, strides and common T.",302,12,C.muted)
      +para(12,202,"Floating-point, library and GPU behavior are separate numerical validation obligations.",302,12,C.ink,600);
    case "solver": return stack(["User-approved objective / tolerance","Legal methods and preconditioners","Optional timed choice + tuning cost","Inspect choice or pin method"]);
    case "mrf": return stack(["3D non-Cartesian transient-state data","Subspace PI-CS + dictionary matching","or direct signal-model inversion","T₁, T₂ and PD if calibrated"]);
    case "lifetime": {
      let out=text(12,18,"Illustrative last-use and workspace assignment",13,600);
      [0,1,2,3,4].forEach(i=>{out+=line(86+i*55,38,86+i*55,165,C.light);out+=text(86+i*55,32,`t${i}`,10,400,C.muted,"middle");});
      out+=text(12,67,"buffer A",12)+rect(86,50,110,24,C.pale,C.mr)
        +text(12,111,"buffer B",12)+rect(196,94,110,24,C.pale,C.mr)
        +text(12,155,"slot 1",12)+rect(86,138,220,24,"#F4F6F7",C.light)+line(196,138,196,162,C.muted)
        +para(12,184,"Reuse a storage slot after last use only, subject to bounds, alignment, aliasing and stream ordering.",300,12,C.muted);
      return out;
    }
    case "cycling": {
      const R=4, rows=6, cell=17;
      let out=text(12,15,"Equal retention, example R = 4",13,600)
        +text(82,40,"Fixed index",12,600,C.ink,"middle")
        +text(240,40,"Cycled index",12,600,C.ink,"middle")
        +text(12,58,"group",10,400,C.muted);
      for(let g=0;g<rows;g++){
        out+=text(18,76+g*cell,`${g+1}`,10,400,C.muted);
        for(let j=0;j<R;j++) {
          out+=rect(43+j*cell,63+g*cell,cell-2,cell-2,j===0?C.mr:C.white,C.light,0);
          out+=rect(201+j*cell,63+g*cell,cell-2,cell-2,j===g%R?C.mr:C.white,C.light,0);
        }
      }
      out+=rect(12,176,12,12,C.mr,C.mr,0)+text(30,187,"retained",11);
      out+=para(12,205,"Toy mask only. Test PSF/conditioning on actual trajectories; cycling does not guarantee incoherence.",308,11,C.muted);
      return out;
    }
    default: throw new Error(`unknown schematic ${name}`);
  }
}
function number(v,label) {
  if(typeof v!=="number"||!Number.isFinite(v)||Math.abs(v)>MAX) throw new Error(`invalid ${label}`);
  return v;
}
function string(v,label) {
  if(typeof v!=="string"||!v.trim()) throw new Error(`missing ${label}`);
  return v;
}
const STATUS = new Set(["ok","oom","unsupported","incorrect","nonconverged","missing","failed"]);
function status(row) {
  if(!STATUS.has(row.status)) throw new Error("explicit status required");
  if(row.status!=="ok") string(row.reason,"failure reason");
  return row.status;
}
function meta(d) {
  for(const k of ["dataset","revision","configuration","source","scope"]) string(d.provenance?.[k],`provenance.${k}`);
  if(!["development","locked-test","public-reference","experimental","simulation","fixture"].includes(d.provenance.scope))
    throw new Error("unrecognized provenance.scope");
}
const fmt=v=>Math.abs(v)>=10000|| (v!==0&&Math.abs(v)<.001)?v.toExponential(1):String(Number(v.toPrecision(3)));
function extent(vals, log, includeZero=false) {
  if(!vals.length) throw new Error("no successful measurements");
  if(log&&vals.some(v=>v<=0)) throw new Error("nonpositive value on log axis");
  let a=Math.min(...vals), b=Math.max(...vals);
  if(includeZero&&!log)a=Math.min(0,a);
  if(a===b){a=log?a/2:a-Math.max(.01,Math.abs(a)*.1);b=log?b*2:b+Math.max(.01,Math.abs(b)*.1);}
  return [a,b];
}
function xy(w,d) {
  string(d.xLabel,"xLabel");string(d.yLabel,"yLabel");
  if(!Array.isArray(d.series)||!d.series.length||d.series.length>6)throw new Error("1–6 series expected");
  let all=[],bad=[];
  for(const s of d.series){string(s.label,"series label");if(!Array.isArray(s.points)||!s.points.length)throw new Error("empty series");
    for(const row of s.points){
      if(status(row)==="ok"){
        number(row.x,"x");number(row.y,"y");
        if(row.ylo!==undefined||row.yhi!==undefined){
          if(number(row.ylo,"lower y bound")>row.y||number(row.yhi,"upper y bound")<row.y)throw new Error("invalid y interval");
        }
        all.push(row);
      }
      else bad.push(row);
    }}
  if(!all.length)return missing(w,"No successful measurements; "+bad.map(b=>b.status).join(", "));
  const left=64,top=20,right=w-20,bottom=155;
  const xlog=d.xScale==="log",ylog=d.yScale==="log";
  const [a,b]=extent(all.map(p=>p.x),xlog);
  const [c,e]=extent(all.flatMap(p=>p.ylo===undefined?[p.y]:[p.ylo,p.y,p.yhi]),ylog);
  const L=(v,log)=>log?Math.log10(v):v;
  const X=v=>left+(L(v,xlog)-L(a,xlog))/(L(b,xlog)-L(a,xlog))*(right-left);
  const Y=v=>bottom-(L(v,ylog)-L(c,ylog))/(L(e,ylog)-L(c,ylog))*(bottom-top);
  let out=line(left,top,left,bottom)+line(left,bottom,right,bottom);
  for(let i=0;i<5;i++){
    const tx=xlog?10**(Math.log10(a)+i/4*(Math.log10(b)-Math.log10(a))):a+i/4*(b-a);
    const ty=ylog?10**(Math.log10(c)+i/4*(Math.log10(e)-Math.log10(c))):c+i/4*(e-c);
    out+=line(X(tx),bottom,X(tx),bottom+4)+text(X(tx),bottom+16,fmt(tx),10,400,C.muted,"middle")
      +line(left-4,Y(ty),left,Y(ty))+text(left-7,Y(ty)+4,fmt(ty),10,400,C.muted,"end")+line(left,Y(ty),right,Y(ty),C.light,.6);
  }
  out+=text((left+right)/2,bottom+35,d.xLabel,12,600,C.ink,"middle")
    +`<g transform="translate(15 ${(top+bottom)/2}) rotate(-90)">${text(0,0,d.yLabel,12,600,C.ink,"middle")}</g>`;
  d.series.forEach((s,i)=>{
    const points=s.points.filter(p=>p.status==="ok").sort((p,q)=>p.x-q.x);
    if(d.connect===true && points.length>1)out+=`<polyline points="${points.map(p=>`${X(p.x)},${Y(p.y)}`).join(" ")}" fill="none" stroke="${COLORS[i]}" stroke-width="1.7"/>`;
    points.forEach(p=>{
      if(p.ylo!==undefined){
        const x=X(p.x),a=Y(p.ylo),b=Y(p.yhi);
        out+=line(x,a,x,b,COLORS[i],1.3)+line(x-4,a,x+4,a,COLORS[i],1.3)+line(x-4,b,x+4,b,COLORS[i],1.3);
      }
      out+=circle(X(p.x),Y(p.y),3.2,COLORS[i]);
    });
    const cols=w>400?3:2,y=202+Math.floor(i/cols)*16,x=12+(i%cols)*(w-24)/cols;
    out+=circle(x+5,y-4,3.8,COLORS[i])+para(x+14,y,s.label,(w-24)/cols-16,11,C.ink,400,1);
  });
  if(bad.length)out+=text(12,252,`${bad.length} non-ok point(s); see input and artifact manifest`,11,600,C.warning);
  return out;
}
function bars(w,d) {
  if(!Array.isArray(d.metrics)||d.metrics.length<1||d.metrics.length>2)throw new Error("bars: one or two distinctly labeled metrics");
  let out="", failures=0;
  d.metrics.forEach((m,j)=>{
    string(m.label,"metric");string(m.unit,"unit");
    const rows=m.values;
    if(!Array.isArray(rows)||!rows.length||rows.length>(d.metrics.length===2?4:8))throw new Error("split crowded bar panels");
    const ok=rows.filter(r=>status(r)==="ok"); failures+=rows.length-ok.length;
    const vals=ok.flatMap(r=>{
      number(r.value,"value");
      if(r.lo===undefined&&r.hi===undefined)return [r.value];
      if(number(r.lo,"lower bar bound")>r.value||number(r.hi,"upper bar bound")<r.value)throw new Error("invalid bar interval");
      return [r.lo,r.value,r.hi];
    });
    if(vals.some(v=>v<0))throw new Error("negative bar value");
    const hi=Math.max(1e-20,...vals),dy=d.metrics.length===2?123:248,y=j*dy;
    out+=text(8,y+13,`${m.label} (${m.unit})`,13,600);
    rows.forEach((r,i)=>{
      string(r.label,"bar label");
      const fy=y+27+i*(d.metrics.length===2?21:25),left=w*.38,ww=w-left-62;
      out+=para(8,fy+8,r.label,left-13,11,C.ink,400,1);
      if(r.status!=="ok")out+=text(left,fy+8,r.status,11,600,C.warning);
      else{
        const idx=r.family==="MRLang"?0:r.family==="reference"?1:(i+2)%COLORS.length;
        out+=rect(left,fy,ww*r.value/hi,12,COLORS[idx],COLORS[idx],0)
          +text(left+ww*r.value/hi+5,fy+10,fmt(r.value),10,400,C.ink);
        if(r.lo!==undefined){
          const a=left+ww*r.lo/hi,b=left+ww*r.hi/hi,ym=fy+6;
          out+=line(a,ym,b,ym,C.ink,1.2)+line(a,ym-4,a,ym+4,C.ink,1.2)+line(b,ym-4,b,ym+4,C.ink,1.2);
        }
      }
    });
  });
  if(failures)out+=text(8,249,`${failures} non-ok measurement(s); see manifest`,11,600,C.warning);
  return out;
}
function images(w,d,root) {
  if(!Array.isArray(d.tiles)||d.tiles.length<1||d.tiles.length>(w>400?8:4))throw new Error("split crowded image panel");
  const scales=new Map();
  const cols=w>400?(d.tiles.length<=3?d.tiles.length:4):Math.min(2,d.tiles.length);
  const rows=Math.ceil(d.tiles.length/cols),cw=(w-14)/cols,ch=245/rows;
  let out="";
  d.tiles.forEach((t,i)=>{
    const x=7+(i%cols)*cw,y=5+Math.floor(i/cols)*ch;
    string(t.label,"image label"); string(t.group,"comparison group");string(t.unit,"unit");
    const a=number(t.vmin,"vmin"),b=number(t.vmax,"vmax");if(a>=b)throw new Error("invalid image scale");
    const key=JSON.stringify([t.unit,a,b,t.cmap??""]);
    if(scales.has(t.group)&&scales.get(t.group)!==key)throw new Error("inconsistent image scale/cmap in comparison group");
    scales.set(t.group,key);
    out+=para(x+2,y+12,t.label,cw-8,11,C.ink,600,1);
    if(status(t)!=="ok"){out+=rect(x+3,y+22,cw-9,ch-45,"#FAF4E9",C.light)+text(x+cw/2,y+ch/2,t.status,12,600,C.warning,"middle");}
    else {
      const resolved=fs.realpathSync(path.resolve(root,string(t.path,"tile path")));
      if(!resolved.startsWith(fs.realpathSync(root)+path.sep))throw new Error("image path outside result root");
      const ext=path.extname(resolved).toLowerCase(),mime=ext===".png"?"image/png":ext===".jpg"||ext===".jpeg"?"image/jpeg":null;
      if(!mime)throw new Error("images must be png/jpeg");
      const bytes=fs.readFileSync(resolved);
      if(mime==="image/png"&&!bytes.subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])))throw new Error("not a PNG");
      if(mime==="image/jpeg"&&!(bytes[0]===255&&bytes[1]===216))throw new Error("not a JPEG");
      out+=`<image x="${x+3}" y="${y+20}" width="${cw-9}" height="${ch-44}" preserveAspectRatio="xMidYMid meet" href="data:${mime};base64,${bytes.toString("base64")}"/>`;
    }
    out+=text(x+cw/2,y+ch-7,`${fmt(a)}–${fmt(b)} ${t.unit}`,10,400,C.muted,"middle");
  });
  return out;
}
function table(w,d){
  if(!Array.isArray(d.columns)||!Array.isArray(d.rows)||!d.columns.length||d.columns.length>5||d.rows.length>6)
    throw new Error("table: <=5 columns and 6 rows; full table is an external artifact");
  const cw=(w-16)/d.columns.length;
  let out=rect(8,4,w-16,32,C.pale,C.light,0);
  d.columns.forEach((c,j)=>out+=para(12+j*cw,17,c,cw-8,11,C.ink,600,2));
  d.rows.forEach((row,i)=>{
    if(!Array.isArray(row)||row.length!==d.columns.length)throw new Error("table width mismatch");
    const y=38+i*32;
    out+=line(8,y+28,w-8,y+28,C.light);
    row.forEach((s,j)=>out+=para(12+j*cw,y+12,String(s),cw-8,11,C.ink,400,2));
  });
  return out;
}
function missing(w,reason) {
  return rect(12,14,w-24,216,"#F8FAFC",C.light,4)+
    text(w/2,75,"DATA REQUIRED — DO NOT SUBMIT",14,700,C.warning,"middle")+
    para(28,110,reason,w-56,13,C.muted);
}
function dataBody(w,d,spec,root,strict) {
  if(!d)return missing(w,spec.input);
  if(d.kind!==spec.kind)throw new Error(`${spec.id}: expected ${spec.kind}, got ${d.kind}`);
  meta(d);
  if(strict&&(["fixture","development"].includes(d.provenance.scope)||d.provenance.stand_in===true))throw new Error("fixture/development/stand-in evidence cannot be a final figure");
  const renderer={xy,bars,images,table}[d.kind];
  return renderer(w,d,root);
}
export function renderAll({data={},root=".",strict=false,only=[]}={}) {
  if(data.schemaVersion!==undefined&&data.schemaVersion!==1)throw new Error("unsupported schema version");
  const panels=data.panels??{};
  for(const id of Object.keys(panels)) if(!PANEL_IDS.has(id))throw new Error(`unknown panel ${id}`);
  const result={};
  for(const fig of FIGURES) {
    if(only.length&&!only.includes(fig.id))continue;
    const W=720,G=16,N=344,H=346;
    let col=0,row=0,body="";
    for(const spec of fig.panels){
      const d=panels[spec.id];
      if(strict&&spec.kind!=="schematic"&&!d){
        if(spec.optional)continue;
        throw new Error(`${fig.id}: missing required panel ${spec.id}`);
      }
      if(spec.span===2&&col){row++;col=0;}
      const w=spec.span===2?2*N+G:N,x=8+col*(N+G),y=56+row*H;
      let inner=spec.kind==="schematic"?schematic(spec.input,w):dataBody(w,d,spec,root,strict);
      const title=para(30,17,spec.title,w-38,14,C.ink,600,2);
      let footer="";
      if(d?.provenance){
        const prov=d.provenance;
        const label=`${prov.dataset} · ${prov.scope}`;
        footer=para(8,330,label,w-16,10,C.muted,400,1);
      }else if(spec.kind==="schematic")footer=text(8,330,"Schematic; not a measured result",10,400,C.muted);
      body+=group(x,y,rect(0,0,w,H-9,C.white,C.light,4)
        +text(9,17,spec.id.replace(/^S?\d+/,""),14,700)
        +title+group(6,48,inner)+footer);
      if(spec.span===2||col){row++;col=0;}else col=1;
    }
    if(col)row++;
    const height=67+row*H;
    const label=strict?"":"FIGURE-FIRST WORKING DRAFT";
    result[fig.id]=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${height}" viewBox="0 0 ${W} ${height}">`
      +rect(0,0,W,height,C.white,C.white,0)+text(12,20,fig.title,18,700)+text(12,40,label,10,600,C.warning)
      +body+"</svg>\n";
  }
  if(!Object.keys(result).length)throw new Error("no matching figures");
  return result;
}
function main(){
  const args=process.argv.slice(2);let input=null,out=null,strict=false;const only=[];
  for(let i=0;i<args.length;i++){
    if(args[i]==="--input") input=args[++i];else if(args[i]==="--out")out=args[++i];
    else if(args[i]==="--only")only.push(args[++i]);else if(args[i]==="--strict")strict=true;
    else throw new Error(`unknown flag ${args[i]}`);
  }
  if(!out)throw new Error("usage: node render.mjs --out DIR [--input panels.json] [--only fig01] [--strict]");
  const data=input?JSON.parse(fs.readFileSync(input,"utf8")):{};
  const root=input?path.dirname(path.resolve(input)):process.cwd();
  const figures=renderAll({data,root,strict,only});
  fs.mkdirSync(out,{recursive:true});
  for(const [id,svg] of Object.entries(figures))fs.writeFileSync(path.join(out,id+".svg"),svg);
  console.log(`Rendered ${Object.keys(figures).length} SVGs: ${out}`);
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))main();
