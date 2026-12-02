(function(){
var $=function(i){return document.getElementById(i)},state={sc:'income_shift',seed:1,st:1},cfg=null,PSI=0.25,reqId=0;
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function fmtP(p){return p<0.0001?'<0.0001':p.toFixed(4)}
function hist(bins,cat){var W=320,H=96,n=bins.length,gw=W/n,bw=gw*0.38,mx=0.001,i;
 for(i=0;i<n;i++){mx=Math.max(mx,bins[i].ref,bins[i].cur)}
 var s='<svg class="hist" viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" role="img" aria-label="Reference and current distribution">';
 for(i=0;i<n;i++){var x=i*gw+gw*0.1,hr=bins[i].ref/mx*(H-16),hc=bins[i].cur/mx*(H-16);
  s+='<rect x="'+x.toFixed(1)+'" y="'+(H-hr).toFixed(1)+'" width="'+bw.toFixed(1)+'" height="'+hr.toFixed(1)+'" fill="#6f8f7a" rx="1.5"/>';
  s+='<rect x="'+(x+bw+1).toFixed(1)+'" y="'+(H-hc).toFixed(1)+'" width="'+bw.toFixed(1)+'" height="'+hc.toFixed(1)+'" fill="#f2b134" rx="1.5"/>'}
 return s+'</svg>'}
function card(f){var flag=f.flagged,t=f.kind==='numeric'?'KS D':'chi2';
 var stat=f.kind==='numeric'?f.ks.toFixed(3):f.chi2.toFixed(1);
 var b='<span class="bd '+(flag?'bad':'ok')+'">'+(flag?'DRIFT FLAGGED':'no drift flagged')+'</span>';
 if(f.injected!==undefined)b+='<span class="bd truth">'+(f.injected?'drift was injected':'nothing injected')+'</span>';
 var labels='';if(f.kind==='categorical'){labels='<div class="leg">'+f.bins.map(function(x){return esc(x.label)}).join(' &middot; ')+'</div>'}
 return '<article class="fc '+(flag?'flag':'clear')+'"><div class="fh"><div><h3>'+esc(f.name)+'</h3><small>'+esc(f.note||'')+'</small></div><div class="badges">'+b+'</div></div>'+hist(f.bins)+labels+
 '<div class="leg"><span><i style="background:#6f8f7a"></i>reference</span><span><i style="background:#f2b134"></i>current</span></div>'+
 '<div class="nums"><div><em>PSI ('+f.psi_label+')</em>'+f.psi.toFixed(3)+'</div><div><em>'+t+'</em>'+stat+'</div><div><em>p-value ('+f.test+')</em>'+fmtP(f.p)+'</div></div>'+
 '<div class="psibar" title="PSI against the 0.25 line"><u style="width:'+Math.min(100,f.psi/0.5*100)+'%"></u><s style="left:50%"></s></div></article>'}
function render(r){var s=r.summary;
 $('summary').innerHTML='<div class="stat"><b>'+s.flagged+'</b><span>FLAGGED</span></div><div class="stat"><b>'+s.injected+'</b><span>INJECTED</span></div><div class="stat '+(s.true_hits===s.injected&&s.injected>0?'good':'')+'"><b>'+s.true_hits+'</b><span>TRUE HITS</span></div><div class="stat '+(s.false_alarms?'bad':'good')+'"><b>'+s.false_alarms+'</b><span>FALSE ALARMS</span></div>';
 $('cards').innerHTML=r.features.map(card).join('')}
function load(){var my=++reqId;$('cards').style.opacity='.5';
 fetch('/api/run?scenario='+state.sc+'&seed='+state.seed+'&strength='+state.st).then(function(r){return r.json()}).then(function(r){if(my!==reqId)return;$('cards').style.opacity='1';render(r)}).catch(function(){$('cards').innerHTML='<p class="err">Could not load. The free server may still be waking up; try again in a moment.</p>';$('cards').style.opacity='1'})}
function chips(){$('chips').innerHTML=Object.keys(cfg.scenarios).map(function(k){return '<button class="chip'+(k===state.sc?' on':'')+'" data-k="'+k+'" type="button">'+esc(cfg.scenarios[k])+'</button>'}).join('');
 document.querySelectorAll('.chip').forEach(function(b){b.onclick=function(){state.sc=b.dataset.k;chips();load()}})}
function bench(){fetch('/api/benchmark').then(function(r){return r.json()}).then(function(b){
 var rows=Object.keys(b.by_scenario).map(function(k){var x=b.by_scenario[k];return '<tr><td>'+esc(x.name)+'</td><td class="n">'+x.true_hits+'</td><td class="n">'+x.missed+'</td><td class="n">'+x.false_alarms+'</td><td class="n">'+(x.recall===null?'n/a':Math.round(x.recall*100)+'%')+'</td></tr>'}).join('');
 var sens=b.sensitivity.map(function(x){return '<tr><td>'+x.strength.toFixed(2)+'</td><td class="n">'+Math.round(x.recall*100)+'%</td></tr>'}).join('');
 $('bench').innerHTML='<p class="muted">Seeds '+b.seeds[0]+' to '+b.seeds[1]+', 1,500 rows per sample, drift strength 1.0, five features per run.</p><div class="tblw"><table><tr><th>Scenario</th><th class="n">Hits</th><th class="n">Missed</th><th class="n">False alarms</th><th class="n">Recall</th></tr>'+rows+'</table></div><p class="muted" style="margin-top:14px">How small a shift is still caught? Share of injected drifts found (three drift scenarios, 30 seeds each):</p><div class="tblw"><table><tr><th>Drift strength</th><th class="n">Found</th></tr>'+sens+'</table></div><p class="muted" style="margin-top:10px">False alarms on the no-drift control come from chance: at p &lt; 0.01 about 1 in 100 feature checks flags by luck.</p>'}).catch(function(){$('bench').innerHTML='<p class="err">Benchmark unavailable right now.</p>'})}
$('strength').oninput=function(){state.st=parseFloat(this.value);$('sv').textContent=state.st.toFixed(2)};
$('strength').onchange=load;
$('newseed').onclick=function(){state.seed=state.seed%9999+1;$('seedv').textContent=state.seed;load()};
$('pdemo').onclick=function(){var a=[],b=[],i,x=17;function rnd(){x=(x*1103515245+12345)%2147483648;return x/2147483648}
 for(i=0;i<60;i++){a.push((50+10*(rnd()+rnd()+rnd()-1.5)).toFixed(1));b.push((56+10*(rnd()+rnd()+rnd()-1.5)).toFixed(1))}
 $('pr').value=a.join(', ');$('pc').value=b.join(', ')};
$('pgo').onclick=function(){$('pout').innerHTML='<p class="muted">Comparing...</p>';
 fetch('/api/paste',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({reference:$('pr').value,current:$('pc').value})}).then(function(r){return r.json().then(function(j){return {ok:r.ok,j:j}})}).then(function(o){
  if(!o.ok){$('pout').innerHTML='<p class="err">'+esc(o.j.detail||'Could not compare.')+'</p>';return}$('pout').innerHTML=card(o.j)}).catch(function(){$('pout').innerHTML='<p class="err">Could not reach the server.</p>'})};
fetch('/api/config').then(function(r){return r.json()}).then(function(c){cfg=c;PSI=c.psi_flag;chips();load();bench()}).catch(function(){$('cards').innerHTML='<p class="err">The free server is waking up. Reload in a minute.</p>'});
})();
