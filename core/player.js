/* Replays a recording in an operator's page: the time of day with its breaks, the picture with zoom
   and labels, the buttons under it, and small helpers for charts and tables. Put into a page by
   core/recording.py; the page needs elements with the ids stage, bar, now and source. */
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const two=n=>String(n).padStart(2,"0"), hm=t=>`${Math.floor(t/3600)}:${two(Math.floor(t/60+1e-6)%60)}`, hms=t=>`${hm(t)}:${two(Math.floor(t+1e-6)%60)}`;
const dur=s=>{ s=Math.max(0,Math.round(s)); const h=Math.floor(s/3600); return `${h?`${h}:${two(Math.floor(s/60)%60)}`:Math.floor(s/60)}:${two(s%60)}`; };
const sum=l=>l.reduce((a,b)=>a+b,0), mean=l=>sum(l)/Math.max(1,l.length);

/* ---- time: a recording may have breaks. Its parts [start, end, second of the video] follow each other in the video ---- */
function recording(parts){
  const len=sum(parts.map(p=>p[1]-p[0])), end=parts[parts.length-1][1];
  const near=(span,n)=>[10,15,30,60,120,300,600,900,1800,3600,7200,14400].find(q=>span/q<=n)||86400;
  return {len,end,open:parts[0][0],parts,near,
    day:v=>{ for(const [a,b,o] of parts) if(v<o+b-a) return a+v-o; return end; },
    clip:t=>{ for(const [a,b,o] of parts){ if(t<a) return o; if(t<b) return o+t-a; } return len; },
    part:t=>Math.max(0,parts.filter(p=>p[0]<=t).length-1),
    /* labels of a time axis from a to b (seconds of the video), and a dashed line where the recording has a break */
    axis(X,y,a,b,n){ const step=near(b-a,n); let g="", last=-1e9; for(const [p,q,o] of parts) for(let t=Math.ceil(p/step)*step;t<=q;t+=step){ const c=o+t-p, x=X(c); if(c<a-1e-6||c>b+1e-6||x-last<44) continue; last=x; g+=`<text x="${x}" y="${y}" text-anchor="${b-c<step*.3?"end":c-a<step*.3?"start":"middle"}">${step<60?hms(t):hm(t)}</text>`; } return g; },
    breaks:(X,y,a=0,b=len)=>parts.slice(1).filter(p=>p[2]>a&&p[2]<b).map(p=>`<line x1="${X(p[2])}" x2="${X(p[2])}" y1="0" y2="${y}" stroke="#f1eefb" stroke-dasharray="3 3"><title>not recorded</title></line>`).join("")};
}

/* ---- charts and files ---- */
const FONT='font-size="12" fill="#9890b4" font-family="Inter,Segoe UI,sans-serif"';
const svgBox=(v,h)=>{ const w=v.clientWidth||700; v.setAttribute("viewBox",`0 0 ${w} ${h}`); v.style.height=h+"px"; return w; };
/* a tooltip over marks that carry data-i; a click opens the mark */
function hoverable(v,text,open){ const box=v.parentElement; let t=box.querySelector(":scope>.tip"); if(!t){ t=document.createElement("div"); t.className="tip"; box.append(t); }
  v.onpointermove=e=>{ const i=e.target.closest("[data-i]")?.dataset.i; if(i===undefined){ t.style.display="none"; return; } const p=box.getBoundingClientRect(); t.textContent=text(i); t.style.display="block"; t.style.left=Math.max(4,Math.min(e.clientX-p.left+12,p.width-t.offsetWidth-6))+"px"; t.style.top=e.clientY-p.top-36+"px"; };
  v.onpointerleave=()=>t.style.display="none"; v.onclick=e=>{ const i=e.target.closest("[data-i]")?.dataset.i; if(i!==undefined&&open) open(i); }; }
function saveCsv(name,rows){ const cell=v=>{ v=String(v??""); if(/^[=+\-@\t\r]/.test(v)&&isNaN(v)) v="'"+v; return /[",\n]/.test(v)?`"${v.replace(/"/g,'""')}"`:v; };
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob(["\ufeff"+rows.map(r=>r.map(cell).join(",")).join("\r\n")],{type:"text/csv"})); a.download=name; a.click(); }
const pictureUrl=code=>code?URL.createObjectURL(new Blob([Uint8Array.from(atob(code),c=>c.charCodeAt(0))],{type:"image/jpeg"})):"";
/* what a person answered stays in this browser, under a key made from the recording */
function memory(name){ let all={}; try{ all=JSON.parse(localStorage.getItem(name)||"{}")||{}; }catch{} return {all,keep(){ try{ localStorage.setItem(name,JSON.stringify(all)); }catch{} }}; }

/* ---- the player ----
   o: {data: {width,height,fps,pace,parts,start,title,note}, clip, paint(p): draw over the picture, still(): an image
   shown instead of the video or null, pick([x,y]): what is there or null, name(what): its tooltip, choose(what),
   drag(from,to,done): a rectangle is pulled (while p.picking), tick(): the shown second has changed, strip(w,X): svg
   of the time bar, speeds, jump: [label, () => time of day]} */
function player(o){
  const D=o.data, W=D.width, H=D.height, fps=D.fps, pace=D.pace||1, R=recording(D.parts), stage=$("stage"), speeds=o.speeds||[1,4,10];
  stage.insertAdjacentHTML("afterbegin",`<canvas aria-label="${esc(o.label||"The picture")}"></canvas>`);
  stage.insertAdjacentHTML("beforeend",'<div class="float" style="right:12px;bottom:12px"><button data-z="-" aria-label="Zoom out">−</button><button data-z="0">Whole picture</button><button data-z="+" aria-label="Zoom in">+</button></div><div class="tip"></div>');
  $("bar").innerHTML=`<button id="play" class="go">Play</button><button data-by="-${o.leap||10}" aria-label="${o.leap||10} seconds back">−${o.leap||10} s</button><button data-by="${o.leap||10}" aria-label="${o.leap||10} seconds on">+${o.leap||10} s</button>${o.jump?`<button id="jump">${esc(o.jump[0])}</button>`:""}<div class="track"><svg id="strip" aria-hidden="true"></svg><input type="range" id="scrub" min="0" max="${R.len-1/fps}" step="${1/fps}" value="0" aria-label="Time"></div><label class="muted">Speed <select id="speed">${speeds.map((s,i)=>`<option value="${s}"${i===(o.speed||0)?" selected":""}>×${s}</option>`).join("")}</select></label>`;
  $("source").innerHTML=`<b>${esc(D.title)}</b> ${esc(D.note).replace(/https?:\/\/[^\s,)&]+[^\s,.)&]/g,u=>`<a href="${u}" target="_blank" rel="noopener">${u.replace(/^https?:\/\/|\/$/g,"")}</a>`)}`; $("source").hidden=!(D.title||D.note); if(D.title) document.title=D.title;
  const video=document.createElement("video"), canvas=stage.querySelector("canvas"), ctx=canvas.getContext("2d"), tip=stage.querySelector(".tip");
  video.muted=true; video.playsInline=true; video.preload="auto";
  const p={R,ctx,video,W,H,T:R.open,v:-1,cw:1,ch:1,view:{k:1,x:0,y:0},hover:null,picking:false};
  let fit=1, pills=[], last=-1, drag=null;
  const whole=()=>{ fit=Math.min(p.cw/W,p.ch/H); p.view={k:fit,x:(p.cw-W*fit)/2,y:(p.ch-H*fit)/2}; };
  p.scr=([x,y])=>[x*p.view.k+p.view.x,y*p.view.k+p.view.y];
  p.outline=q=>{ ctx.beginPath(); q.forEach((c,i)=>i?ctx.lineTo(...p.scr(c)):ctx.moveTo(...p.scr(c))); ctx.closePath(); };
  p.corners=(b,c,on)=>{ const [x0,y0]=p.scr([b[0],b[1]]), [x1,y1]=p.scr([b[2],b[3]]), r=Math.min(14,(x1-x0)/4); for(const [w,k] of [[on?6:4.5,"rgba(0,0,0,.55)"],[on?3.5:2.2,c]]){ ctx.lineWidth=w; ctx.strokeStyle=k; ctx.beginPath(); for(const [x,y,sx,sy] of [[x0,y0,1,1],[x1,y0,-1,1],[x0,y1,1,-1],[x1,y1,-1,-1]]){ ctx.moveTo(x+sx*r,y); ctx.lineTo(x,y); ctx.lineTo(x,y+sy*r); } ctx.stroke(); } };
  /* a label; labels step aside for each other. [x,y] on the screen: middle of the lower edge */
  p.pill=(text,x,y,fill,ink="#0b0814",big)=>{ ctx.font=`600 ${big?14:12.5}px Inter,"Segoe UI Variable Text","Segoe UI",system-ui,sans-serif`; const w=ctx.measureText(text).width+14, h=big?22:19; x=Math.min(p.cw-w-4,Math.max(4,x-w/2)); y=Math.max(4,y-h); for(let i=0;i<8;i++){ const q=pills.find(q=>x<q[0]+q[2]+3&&x+w+3>q[0]&&y<q[1]+q[3]+3&&y+h+3>q[1]); if(!q) break; y=q[1]-h-4; } if(y<4) y=4; pills.push([x,y,w,h]); ctx.fillStyle="rgba(12,14,16,.75)"; ctx.beginPath(); ctx.roundRect(x-1.5,y-1.5,w+3,h+3,5); ctx.fill(); ctx.fillStyle=fill; ctx.beginPath(); ctx.roundRect(x,y,w,h,4); ctx.fill(); ctx.fillStyle=ink; ctx.textAlign="left"; ctx.textBaseline="middle"; ctx.fillText(text,x+7,y+h/2+1); };
  /* the last picture stays while the video looks for the next one: no black flash */
  const kept=document.createElement("canvas"); kept.width=0;
  const keep=()=>{ if(kept.width!==video.videoWidth){ kept.width=video.videoWidth; kept.height=video.videoHeight; } kept.getContext("2d").drawImage(video,0,0); };
  p.draw=()=>{ if(p.v<0) return; pills=[]; const d=devicePixelRatio||1; ctx.setTransform(d,0,0,d,0,0); ctx.fillStyle="#030206"; ctx.fillRect(0,0,p.cw,p.ch); const s=o.still&&o.still(); if(s) ctx.drawImage(s,p.view.x,p.view.y,W*p.view.k,H*p.view.k); else if(!o.still||s===null){ if(video.readyState>=2&&!video.seeking) keep(); if(kept.width) ctx.drawImage(kept,p.view.x,p.view.y,W*p.view.k,H*p.view.k); } o.paint(p);
    if(drag?.box){ const [a,b]=[p.scr(drag.box[0]),p.scr(drag.box[1])]; ctx.setLineDash([6,4]); ctx.lineWidth=2; ctx.strokeStyle="#f1eefb"; ctx.strokeRect(a[0],a[1],b[0]-a[0],b[1]-a[1]); ctx.setLineDash([]); } };
  new ResizeObserver(()=>{ const r=stage.getBoundingClientRect(), d=devicePixelRatio||1; if(!r.width) return; const zoomed=p.view.k/fit>1.01; p.cw=r.width; p.ch=r.height; canvas.width=p.cw*d; canvas.height=p.ch*d; if(zoomed) fit=Math.min(p.cw/W,p.ch/H); else whole(); p.draw(); }).observe(stage);
  const at=e=>{ const r=canvas.getBoundingClientRect(); return [(e.clientX-r.left-p.view.x)/p.view.k,(e.clientY-r.top-p.view.y)/p.view.k]; }, inside=([x,y])=>[Math.min(W,Math.max(0,x)),Math.min(H,Math.max(0,y))];
  function zoom(k,cx=p.cw/2,cy=p.ch/2){ const n=Math.min(fit*6,Math.max(fit,p.view.k*k)), g=n/p.view.k; if(n===fit) whole(); else p.view={k:n,x:cx-(cx-p.view.x)*g,y:cy-(cy-p.view.y)*g}; p.draw(); }
  canvas.onpointerdown=e=>{ canvas.setPointerCapture(e.pointerId); drag={x:e.clientX,y:e.clientY,vx:p.view.x,vy:p.view.y,moved:false,from:inside(at(e))}; };
  canvas.onpointermove=e=>{ if(drag){ const dx=e.clientX-drag.x, dy=e.clientY-drag.y; if(Math.hypot(dx,dy)>4) drag.moved=true; if(drag.moved){ if(p.picking) drag.box=[drag.from,inside(at(e))]; else { stage.classList.add("pan"); p.view.x=drag.vx+dx; p.view.y=drag.vy+dy; } p.draw(); } return; }
    const h=o.pick?o.pick(at(e)):null; if(h!==p.hover){ p.hover=h; p.draw(); } if(h===null){ tip.style.display="none"; return; } tip.textContent=o.name(h); tip.style.display="block"; const r=stage.getBoundingClientRect(); tip.style.left=Math.min(e.clientX-r.left+14,p.cw-tip.offsetWidth-6)+"px"; tip.style.top=Math.max(4,e.clientY-r.top-34)+"px"; };
  canvas.onpointerup=e=>{ stage.classList.remove("pan"); const d=drag; drag=null; if(!d) return; if(d.box){ o.drag(d.box[0],d.box[1]); p.draw(); } else if(!d.moved&&o.choose) o.choose(o.pick?o.pick(at(e)):null,at(e)); };
  canvas.onpointerleave=()=>{ p.hover=null; tip.style.display="none"; p.draw(); };
  canvas.addEventListener("wheel",e=>{ e.preventDefault(); const r=canvas.getBoundingClientRect(); zoom(e.deltaY<0?1.2:1/1.2,e.clientX-r.left,e.clientY-r.top); },{passive:false});
  stage.addEventListener("click",e=>{ const z=e.target.closest("[data-z]")?.dataset.z; if(z==="0"){ whole(); p.draw(); } else if(z) zoom(z==="+"?1.5:1/1.5); });
  /* playing: the video element runs pace times faster than the recording it holds */
  p.set=v=>{ v=Math.min(R.len-1/fps,Math.max(0,v)); p.v=v; p.T=R.day(v+1e-4); $("scrub").value=v; const s=Math.floor(p.T); if(s!==last){ last=s; $("now").textContent=hms(p.T); $("scrub").setAttribute("aria-valuetext",hms(p.T)); o.tick(); } p.draw(); };
  p.seek=v=>{ v=Math.min(R.len-1/fps,Math.max(0,v)); video.pause(); video.currentTime=(v+.5/fps)/pace; last=-1; p.set(v); }; p.go=t=>p.seek(R.clip(t));
  p.again=()=>{ last=-1; p.set(p.v); };
  video.addEventListener("seeked",()=>p.draw()); video.addEventListener("ended",()=>p.set(R.len));
  if(video.requestVideoFrameCallback){ const f=(_,m)=>{ video.paused?p.draw():p.set(m.mediaTime*pace); video.requestVideoFrameCallback(f); }; video.requestVideoFrameCallback(f); } else video.addEventListener("timeupdate",()=>video.paused?p.draw():p.set(video.currentTime*pace));
  const rate=()=>{ video.playbackRate=+$("speed").value/pace; };
  video.onplay=()=>$("play").textContent="Pause"; video.onpause=()=>{ $("play").textContent="Play"; p.set(Math.floor(video.currentTime*pace*fps+1e-3)/fps); };
  $("play").onclick=()=>{ if(video.paused){ if(p.v>=R.len-.5) video.currentTime=0; rate(); video.play(); } else video.pause(); }; $("speed").onchange=rate;
  $("scrub").oninput=e=>p.seek(+e.target.value); $("bar").addEventListener("click",e=>{ const b=e.target.closest("[data-by]"); if(b) p.seek(p.v+ +b.dataset.by); });
  if(o.jump) $("jump").onclick=()=>{ const t=o.jump[1](); if(t!==null) p.go(t); };
  p.strip=()=>{ const s=$("strip"), w=svgBox(s,44), X=v=>4+(w-8)*v/R.len; s.innerHTML=`<rect x="4" width="${w-8}" height="28" fill="#181229"/>${o.strip(X,w)}${R.breaks(X,44)}<g font-size="11" fill="#9890b4" font-family="Inter,Segoe UI,sans-serif">${R.axis(X,42,0,R.len,w<560?4:7)}</g>`; };
  addEventListener("resize",p.strip);
  addEventListener("keydown",e=>{ if(/INPUT|SELECT|BUTTON|TEXTAREA/.test(e.target.tagName)||document.querySelector("dialog[open]")) return; if(e.key===" "){ e.preventDefault(); $("play").click(); } if(e.key==="ArrowLeft") p.seek(p.v-(o.leap||10)); if(e.key==="ArrowRight") p.seek(p.v+(o.leap||10)); });
  p.start=()=>{ video.addEventListener("loadeddata",()=>{ video.currentTime=(p.v+.5/fps)/pace; },{once:true}); video.src=o.clip.startsWith("file:")?o.clip.slice(5):URL.createObjectURL(new Blob([Uint8Array.from(atob(o.clip),c=>c.charCodeAt(0))],{type:"video/mp4"})); p.strip(); p.set(R.clip(D.start)); };
  return p;
}
/* pages of one document: buttons with data-go show the element with that id */
function pages(ids,shown){ const go=id=>{ for(const x of ids) $(x).hidden=x!==id; document.querySelectorAll("[data-go]").forEach(b=>b.dataset.go===id?b.setAttribute("aria-current","page"):b.removeAttribute("aria-current")); shown(id); }; document.querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>go(b.dataset.go)); return go; }
