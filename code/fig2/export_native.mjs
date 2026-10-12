import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath, pathToFileURL} from 'node:url';
if(process.argv.includes('--help')){console.log('Usage: node export_native.mjs --b-image <Fig2b.png> [--output-dir <directory>]\nOptional editable PPTX exporter; requires @oai/artifact-tool. Use plot_fig2.py for portable PDF/SVG/PNG export.');process.exit(0);}
const {Presentation,PresentationFile}=await import(process.env.ARTIFACT_TOOL_MODULE??'@oai/artifact-tool');

const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const repo=ROOT;
const outFlag=process.argv.indexOf('--output-dir');
const OUT=outFlag>=0?path.resolve(process.argv[outFlag+1]):path.join(repo,'results/fig2');
const WIDTH_CM=13.697384777321782, HEIGHT_CM=5.896877777777778;
const W=6260,H=2695,S=WIDTH_CM/2.54*96/W;
const A_ONLY=process.argv.includes('--a-only');
const FORMAL=process.argv.includes('--formal');
const bFlag=process.argv.indexOf('--b-image');
const suppliedB=bFlag>=0?path.resolve(process.argv[bFlag+1]):null;
const stemFlag=process.argv.indexOf('--stem');
const requestedStem=stemFlag>=0?process.argv[stemFlag+1]:null;
if(requestedStem && !/^[A-Za-z0-9_-]+$/.test(requestedStem))throw new Error('Output stem must contain only letters, digits, underscores or hyphens.');
if(FORMAL && !A_ONLY && !suppliedB)throw new Error('Formal full Figure 2 requires a reviewed, corrected b panel.');
const CANVAS_W=A_ONLY?2670:W;
const FINAL_WIDTH_CM=A_ONLY?WIDTH_CM*2670/W:WIDTH_CM;
const stem=requestedStem??'Fig2';
const FINAL_DIR=OUT;
const objects=[];
const C={background:'#f2f6f9',electron:'#4472c4',level:'#bdcee8',dot:'#8eaadc',hollow:'#e2edf7',hollowline:'#a8c1e4',photon:'#c00000'};
const record=o=>(objects.push(o),o);
const rect=(id,x,y,w,h,fill)=>record({id,type:'rect',x,y,w,h,fill});
const circle=(id,x,y,r,fill,lineFill='none',lineWidth=0,lineStyle='solid')=>record({id,type:'ellipse',x:x-r,y:y-r,w:2*r,h:2*r,fill,lineFill,lineWidth,lineStyle});
const poly=(id,points,fill,lineFill='none',lineWidth=0,lineStyle='solid',close=true)=>record({id,type:'path',points,fill,lineFill,lineWidth,lineStyle,close});
const text=(id,txt,x,y,w,h,fontSize=130,font='Arial',bold=false,italic=false,rotation=0)=>record({id,type:'text',txt,x,y,w,h,fontSize,font,bold,italic,rotation});

rect('classical-background',598,410,1026,1796,C.background);
rect('quantum-background',1640,410,1026,1796,C.background);
poly('PINEM-momentum-axis',[[427,381],[483,498],[439,463],[418,2261],[396,2261],[412,463],[370,492]],'#000000');
text('panel-a','a',148,67,170,270,250,'Arial',true);
text('panel-b','b',FORMAL?2740:2811,FORMAL?67:112,180,270,250,'Arial',true);
text('PINEM-axis-label','PINEM Synthetic Lattice',-640,1143,1800,190,144,'Arial',false,false,270);
text('classical-label','Classical regime',623,2225,1020,165,129);
text('quantum-label','Quantum regime',1660,2229,1010,165,129);

for (const [regime,cx,x0,x1,levels,dots] of [
    ['classical',1126,835,1442,[796,1127,1453,1824],[506,604,2016,2114]],
    ['quantum',2175,1872,2478,[793,1123,1448,1816],[506,604,2011,2109]],
]){
  for (let j=0;j<levels.length;j++){
    poly(`${regime}-momentum-level-${j}`,[[x0,levels[j]],[x1,levels[j]]],'none',C.level,9,'solid',false);
    if(j===0 || j===3) circle(`${regime}-occupied-electron-${j}`,cx,levels[j]+3,48,C.electron);
    else circle(`${regime}-unoccupied-state-${j}`,cx,levels[j]+2,47,C.hollow,C.hollowline,6,'dashed');
  }
  for (let j=0;j<dots.length;j++) circle(`${regime}-ladder-continuation-${j}`,cx,dots[j],13,C.dot);
}

// Each transition arrow is a standalone native custom polygon with an editable gradient.
const arrowGradient=(reverse=false)=>({type:'gradient',gradientKind:'linear',angleDeg:90,stops:[
  {offset:0,color:reverse?'#e2edf7':'#a8c1e4'},
  {offset:100000,color:reverse?'#a8c1e4':'#e2edf7'}]});
function arrow(id,cx,y0,y1,up){
  const points=up?[[cx,y0],[cx+31,y0+64],[cx+11,y0+64],[cx+11,y1],[cx-11,y1],[cx-11,y0+64],[cx-31,y0+64]]:
    [[cx-11,y0],[cx+11,y0],[cx+11,y1-64],[cx+31,y1-64],[cx,y1],[cx-31,y1-64],[cx-11,y1-64]];
  poly(id,points,arrowGradient(!up));
}
arrow('classical-absorption-arrow',1126,891,1032,true);
arrow('classical-emission-arrow',1126,1573,1710,false);
arrow('quantum-absorption-arrow',2175,882,1024,true);
arrow('quantum-emission-arrow',2175,1573,1710,false);

function smoothPhoton(id,x,y,direction=1){
  const points=[];
  for(let i=0;i<=260;i+=4){
    const yy=i<45 || i>221?y:y-33*Math.sin((i-45)/88*2*Math.PI);
    points.push([x+direction*i,yy]);
  }
  poly(id,points,'none',C.photon,9,'solid',false);
  const end=x+direction*287;
  poly(id+'-arrowhead',[[end,y],[end-direction*29,y-14],[end-direction*29,y+14]],C.photon);
}
smoothPhoton('classical-absorbed-photon',735,979,1);
smoothPhoton('classical-emitted-photon',1018,1651,-1);

poly('quantum-absorbed-photon',[[1797,1028],[1838,1011],[1848,960],[1871,975],[1905,1001],[1923,983],[1934,925],[1962,942],[1996,972],[2013,952],[2020,912],[2067,890]],'none',C.photon,9,'dotted',false);
poly('quantum-absorbed-photon-arrowhead',[[2072,882],[2040,882],[2055,909]],C.photon);
poly('quantum-virtual-photon-middle',[[1773,1430],[1770,1391],[1727,1378],[1787,1341],[1730,1324],[1728,1307],[1792,1270],[1750,1241],[1760,1200],[1754,1170]],'none','#d98d8d',9,'dotted',false);
poly('quantum-virtual-photon-middle-arrowhead',[[1754,1135],[1741,1163],[1768,1163]],'#d98d8d');
poly('quantum-emitted-photon',[[2074,1667],[2033,1648],[2014,1658],[1990,1616],[1978,1620],[1929,1660],[1925,1590],[1892,1597],[1855,1620],[1853,1546],[1801,1557]],'none','#e8c3c3',9,'dotted',false);
poly('quantum-emitted-photon-arrowhead',[[1795,1559],[1826,1561],[1812,1587]],'#e8c3c3');

// Electron symbols remain separate editable text objects, including raised charge signs.
function electronSymbol(id,x,y){
  text(id+'-e','e',x+7,y-37,96,190,165,'Times New Roman',false,true);
  text(id+'-charge','−',x+97,y-27,100,135,110,'Arial');
}
electronSymbol('classical-upper',875,646);
electronSymbol('classical-lower',808,1841);
electronSymbol('quantum-upper',2305,641);
electronSymbol('quantum-lower',2283,1647);


// Momentum labels are native editable text; q_L uses a separate lowered L.
text('single-bottom-state','k',1220,1683,420,145,115,'Times New Roman',false,true);
text('single-second-state','k+q',1220,1312,420,145,115,'Times New Roman',false,true);
text('single-second-L','L',1407,1377,72,100,80,'Times New Roman');
text('single-third-state','k+2q',1220,986,420,145,115,'Times New Roman',false,true);
text('single-third-L','L',1465,1051,72,100,80,'Times New Roman');
text('single-top-state','k+3q',1220,655,420,145,115,'Times New Roman',false,true);
text('single-top-L','L',1465,720,72,100,80,'Times New Roman');
text('exchange-bottom-state','k',2320,1835,420,145,115,'Times New Roman',false,true);
text('exchange-second-state','k+q',2320,1307,420,145,115,'Times New Roman',false,true);
text('exchange-second-L','L',2507,1372,72,100,80,'Times New Roman');
text('exchange-third-state','k′−q',2320,982,420,145,115,'Times New Roman',false,true);
text('exchange-third-L','L',2532,1047,72,100,80,'Times New Roman');
text('exchange-top-state','k′',2488,757,420,145,115,'Times New Roman',false,true);

await fs.mkdir(path.join(OUT,'build'),{recursive:true});
await fs.mkdir(path.join(OUT,'output'),{recursive:true});
const deck=Presentation.create({slideSize:{width:CANVAS_W*S,height:HEIGHT_CM/2.54*96}});
const slide=deck.slides.add();slide.background.fill='#ffffff';
const bPath=suppliedB??path.join(OUT,'Fig2b.png');
const bbytes=A_ONLY?null:await fs.readFile(bPath);
if(!A_ONLY)slide.images.add({blob:bbytes.buffer.slice(bbytes.byteOffset,bbytes.byteOffset+bbytes.byteLength),contentType:'image/png',
  name:FORMAL?'saved-data-corrected-coordinate-b-heatmap':'original-manuscript-b-heatmap-reference',
  alt:FORMAL?'Figure 2b drawn directly from the public saved NPZ arrays without recalculating the potential. Both heatmap and contour use V_pair.T, with recoil on the horizontal axis and coupling on the vertical axis. Formula audit associates the saved data with Q=0.00006 nm^-3; Q is not NPZ metadata. The b panel letter is separately editable.':'Unchanged current-manuscript Figure 2b. Native editable b panel letter is overlaid separately.',
  fit:'contain',position:{left:2670*S,top:0,width:3590*S,height:H*S}});
for(const o of objects){
  if(A_ONLY && o.id==='panel-b')continue;
  const noneLine={style:'solid',fill:'none',width:0};
  if(o.type==='text'){
    const sh=slide.shapes.add({geometry:'textbox',name:o.id,position:{left:o.x*S,top:o.y*S,width:o.w*S,height:o.h*S,rotation:o.rotation},fill:'none',line:noneLine});
    sh.text=o.txt;
    sh.text.style={typeface:o.font,fontSize:o.fontSize*S,bold:o.bold,italic:o.italic,color:'#000000',
      insets:0,wrap:'none',autoFit:'none',alignment:o.alignment??'left',verticalAlignment:'top'};
  }else if(o.type==='rect' || o.type==='ellipse'){
    slide.shapes.add({geometry:o.type,name:o.id,position:{left:o.x*S,top:o.y*S,width:o.w*S,height:o.h*S},fill:o.fill,
      line:{style:o.lineStyle??'solid',fill:o.lineFill??'none',width:(o.lineWidth??0)*S}});
  }else{
    const xs=o.points.map(p=>p[0]),ys=o.points.map(p=>p[1]);
    const xmin=Math.min(...xs),ymin=Math.min(...ys),ww=Math.max(1,Math.max(...xs)-xmin),hh=Math.max(1,Math.max(...ys)-ymin);
    const commands=o.points.map((p,i)=>({[i?'lineTo':'moveTo']:{x:(p[0]-xmin)*S,y:(p[1]-ymin)*S}}));
    if(o.close)commands.push({close:{}});
    slide.shapes.add({geometry:'custom',name:o.id,position:{left:xmin*S,top:ymin*S,width:ww*S,height:hh*S},fill:o.fill,
      line:{style:o.lineStyle??'solid',fill:o.lineFill??'none',width:(o.lineWidth??0)*S},
      customPaths:[{width:ww*S,height:hh*S,commands}]});
  }
}
slide.speakerNotes.text='Final revised Figure 2. Direct momentum-state labels in panel a; panel b reads the unchanged public pairing-potential array. The final V2 Classical regime / Quantum regime labels are retained.';
const writeBlob=async(p,b)=>fs.writeFile(p,new Uint8Array(await b.arrayBuffer()));
await fs.writeFile(path.join(OUT,'build',stem+'.geometry.json'),JSON.stringify({canvas_source_pixels:[CANVAS_W,H],slide_cm:[FINAL_WIDTH_CM,HEIGHT_CM],source_to_css_px:S,objects:objects.filter(o=>!A_ONLY||o.id!=='panel-b')},null,2));
await writeBlob(path.join(OUT,'build',stem+'.preview.png'),await deck.export({slide,format:'png',scale:6}));
// Use plot_fig2.py for portable vector PDF and SVG exports.
await writeBlob(path.join(FINAL_DIR,stem+'.png'),await deck.export({slide,format:'png',scale:6.25}));
await (await PresentationFile.exportPptx(deck)).save(path.join(FINAL_DIR,stem+'.pptx'));
console.log(JSON.stringify({output:FINAL_DIR,stem}));
