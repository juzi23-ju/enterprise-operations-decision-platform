'use strict';
const $ = id => document.getElementById(id);
let identity = null, conversation = null, activeRun = null, eventStream = null;
const tickets = new Map();
const titles = {chat:'决策对话',knowledge:'知识与依据',approvals:'确认与审批',procurement:'采购决策（synthetic）',feedback:'轨迹反馈',audit:'审计记录',settings:'平台与连接'};
function notice(text='') {$('notice').textContent=text;}
async function api(path, method='GET', body) {
  const response = await fetch('/api'+path,{method,credentials:'same-origin',headers:{'Content-Type':'application/json','X-Ops-UI':'1'},body:body===undefined?undefined:JSON.stringify(body)});
  const data = await response.json();
  if(!response.ok) throw Error(data.error || '请求失败');
  return data;
}
function guarded(fn) {return async event=>{event?.preventDefault();try{notice();await fn(event);}catch(error){notice(error.message);}};}
function node(tag,text,className) {const el=document.createElement(tag);el.textContent=text;if(className)el.className=className;return el;}
function button(text,fn){const el=node('button',text);el.type='button';el.addEventListener('click',guarded(fn));return el;}
function card(parent,title,body,meta){const article=document.createElement('article');article.append(node('h3',title),node('p',body));if(meta)article.append(node('div',meta,'muted'));parent.append(article);return article;}
function message(role,text){const el=node('div','','message '+role);el.append(node('span',role==='user'?'YOU':'OPERATIONS ASSISTANT','message-label'),node('div',text));$('messages').append(el);return el.lastChild;}
async function refreshIdentity(){
  try{identity=await api('/auth/me');}catch{identity=null;}
  $('login-box').hidden=!!identity;$('workspace').hidden=!identity;
  $('identity').textContent=identity?identity.tenant+' / '+identity.id+' · '+identity.role:'尚未登录';
  if(identity){$('publish-box').hidden=identity.role!=='admin';await history();await settings();}
  const procKey=identity?identity.tenant+'/'+identity.id:null;
  if(procKey!==procOwner){procOwner=procKey;procReset();}
  $('proc-login-hint').hidden=!!identity;$('proc-form').hidden=!identity;
}
async function history(){
  const rows=await api('/conversations');$('history').replaceChildren();
  for(const row of rows)$('history').append(button(row.id.slice(0,12)+' · '+new Date(row.created*1000).toLocaleTimeString(),async()=>{
    conversation=row.id;showPanel('chat');$('messages').replaceChildren();
    for(const run of (await api('/runs?conversation='+encodeURIComponent(row.id))).reverse()){message('user',run.message);message('assistant',run.result?.answer||run.status);}
  }));
}
async function settings(){
  const [caps,tools]=await Promise.all([api('/capabilities'),api('/tools')]);
  $('capabilities').textContent=JSON.stringify(caps,null,2);
  $('runtime-badge').textContent=caps.execution_engine==='aegis'?'AEGIS · READ ONLY':'LOCAL · TEST MODE';
  $('tools').textContent=tools.map(x=>x.name+' · '+x.risk+'\n'+x.description).join('\n\n');
  $('backend').options[1].disabled=!caps.cloud_model_configured;
  const models=await loadModels();
  if(models){const selected=models.connections.find(item=>item.id===models.default_connection_id);caps.cloud_model_configured=!!selected?.has_key||caps.cloud_model_configured;caps.model_manager=models.source;caps.default_model=selected?.model||null;$('capabilities').textContent=JSON.stringify(caps,null,2);}
}

let modelConnections=[];
async function loadModels(){
  const admin=identity?.role==='admin';$('model-admin-form').hidden=!admin;$('model-bind-form').hidden=!admin;
  try{
    const state=await api('/model/connections');modelConnections=state.connections;
    $('model-status').textContent='复用 Aegis 模型连接 · Key 仅从服务端环境读取';
    $('model-connection').replaceChildren(node('option','默认连接'));$('model-connection').firstChild.value='';
    $('model-binding').replaceChildren(node('option','不绑定（Reference）'));$('model-binding').firstChild.value='';
    $('model-key-env').replaceChildren();
    for(const item of state.env_variables){if(!item.base_url)continue;const option=node('option',item.name);option.value=item.name;option.dataset.endpoint=item.base_url;$('model-key-env').append(option);}
    $('model-base-url').value=$('model-key-env').selectedOptions[0]?.dataset.endpoint||'';
    $('model-cards').replaceChildren();
    for(const item of modelConnections){
      for(const id of ['model-connection','model-binding']){const option=node('option',item.name+' · '+item.model);option.value=item.id;if(id==='model-connection')option.disabled=!item.has_key;$(id).append(option);}
      const article=card($('model-cards'),item.name,item.model+'\n'+item.base_url,item.api_key_env+' · '+(item.has_key?'环境凭据就绪':'环境凭据缺失'));
      if(admin){article.append(button('编辑连接',async()=>{$('model-edit-id').value=item.id;$('model-name').value=item.name;$('model-name-id').value=item.model;$('model-key-env').value=item.api_key_env;$('model-base-url').value=item.base_url;}),button('测试连接',async()=>{const result=await api('/model/connections/'+encodeURIComponent(item.id)+'/test','POST');$('model-status').textContent=result.message; }));}
    }
    $('model-binding').value=state.default_connection_id||'';$('model-default-backend').value=state.default_backend;
    const bound=modelConnections.find(item=>item.id===state.default_connection_id);
    $('backend').options[1].disabled=!(bound?.has_key||!bound&&$('backend').options[1].disabled===false);
    $('backend').options[1].textContent=bound?'LLM · '+bound.model:'Cloud · 显式配置';
    if(!activeRun)$('backend').value=state.default_backend;
    return state;
  }catch(error){$('model-status').textContent='模型管理暂不可用：'+error.message;}
}
$('model-key-env').addEventListener('change',()=>{$('model-base-url').value=$('model-key-env').selectedOptions[0]?.dataset.endpoint||'';});
$('model-refresh').addEventListener('click',guarded(loadModels));
$('model-new').addEventListener('click',()=>{$('model-edit-id').value='';$('model-name').value='百炼 1214';$('model-name-id').value='deepseek-v4.1-flash-1214';});
$('model-admin-form').addEventListener('submit',guarded(async()=>{
  const payload={name:$('model-name').value,model:$('model-name-id').value,base_url:$('model-base-url').value,api_key_source:'env',api_key_env:$('model-key-env').value};
  if($('model-edit-id').value)payload.id=$('model-edit-id').value;
  const saved=await api('/model/connections','POST',payload);await loadModels();$('model-binding').value=saved.id;notice('模型连接已由 Aegis 保存，请选择默认后端并绑定。');
}));
$('model-bind-form').addEventListener('submit',guarded(async()=>{
  await api('/model/binding','PUT',{connection_id:$('model-binding').value||null,default_backend:$('model-default-backend').value});await settings();notice('当前租户模型绑定已保存。');
}));
function showPanel(name){
  document.querySelectorAll('.panel').forEach(p=>p.hidden=p.id!=='panel-'+name);
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.panel===name));
  $('page-title').textContent=titles[name];
}
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',guarded(async()=>{
  const name=b.dataset.panel;showPanel(name);
  if(!identity){if(name==='procurement')notice('请先登录后再查看采购决策面板。');return;}
  if(name==='approvals')await Promise.all([proposals(),vnRefresh()]);if(name==='feedback')await feedback();
  if(name==='audit')await audit();if(name==='settings')await settings();
})));
$('credential-file').addEventListener('change',guarded(async event=>{
  const file=event.target.files[0];if(!file)return;if(file.size>4096)throw Error('身份文件过大');
  const data=JSON.parse(await file.text());
  await api('/auth/login','POST',{credential:data.credential});event.target.value='';conversation=null;await refreshIdentity();
}));
$('logout').addEventListener('click',guarded(async()=>{
  eventStream?.close();await api('/auth/logout','POST');conversation=null;tickets.clear();vnReset();procReset();showPanel('chat');
  $('messages').replaceChildren();$('trace').textContent='';$('history').replaceChildren();await refreshIdentity();
}));
$('new-chat').addEventListener('click',()=>{conversation=null;$('messages').replaceChildren();$('trace').textContent='';showPanel('chat');});
document.querySelectorAll('[data-prompt]').forEach(b=>b.addEventListener('click',()=>{$('message').value=b.dataset.prompt;$('message').focus();}));
$('chat-form').addEventListener('submit',guarded(async()=>{
  if(activeRun)throw Error('当前运行尚未结束');
  const text=$('message').value.trim();if(!text)return;
  if($('messages').querySelector('.empty'))$('messages').replaceChildren();
  message('user',text);const answer=message('assistant','正在检索与调用只读工具…');$('trace').textContent='';
  const row=await api('/runs','POST',{message:text,conversation_id:conversation,idempotency_key:crypto.randomUUID(),backend:$('backend').value,model_connection_id:$('model-connection').value||null,budget:{tokens:Number($('budget').value)}});
  conversation=row.conversation_id;activeRun=row.id;$('feedback-run').value=row.id;$('cancel').disabled=false;$('send').disabled=true;$('message').value='';
  eventStream?.close();const source=new EventSource('/api/runs/'+row.id+'/events');eventStream=source;
  let preview=null;vnPlan=null;
  const types=['queued','running','tool_result','completed','clarification_needed','failed','cancelled','budget_exceeded','interrupted','cancel_requested'];
  for(const type of types)source.addEventListener(type,guarded(async event=>{
    const data=JSON.parse(event.data);$('trace').textContent+=type+': '+JSON.stringify(data,null,2)+'\n';
    if(type==='tool_result'&&data.tool==='prepare_replenishment_plan'&&data.result?.status==='preview_only')preview=data.result;
    if(type==='completed'&&preview&&activeRun===row.id){
      vnPlan={plan:preview,turn:row.id};
      notice('补货预览已生成，可在「确认与审批」核对明细。');
    }
    if(['completed','clarification_needed','failed','cancelled','budget_exceeded','interrupted'].includes(type)){
      answer.textContent=data.result?.answer||data.result?.error||type;
      $('run-meta').textContent='运行 '+row.id+' · '+type+' · '+JSON.stringify(data.usage||{});
        if(data.usage?.shadow) $('run-meta').textContent+=' · 影子路由（仅观察）'+data.usage.shadow.via;
      source.close();activeRun=null;$('cancel').disabled=true;$('send').disabled=false;await history();
    }
  }));
  source.onerror=()=>{if(source.readyState===EventSource.CLOSED){activeRun=null;$('send').disabled=false;$('cancel').disabled=true;notice('事件流已关闭，可从最近会话读取运行结果。');}};
}));
$('cancel').addEventListener('click',guarded(async()=>{if(activeRun)await api('/runs/'+activeRun+'/cancel','POST');}));
$('search-form').addEventListener('submit',guarded(async()=>{
  const result=await api('/knowledge/search','POST',{query:$('query').value,strategy:$('strategy').value});
  $('hits').replaceChildren();$('search-meta').textContent=result.strategy+' · '+result.latency_ms+' ms · '+result.hits.length+' 个依据'+(result.abstain?' · 无依据，弃答':'');
  for(const hit of result.hits)card($('hits'),'['+hit.id+'] '+hit.title,hit.body,hit.origin+' · v'+hit.version+' · SHA256 '+hit.digest);
}));
$('publish-form').addEventListener('submit',guarded(async()=>{
  await api('/knowledge/documents','PUT',{id:$('doc-id').value,title:$('doc-title').value,body:$('doc-body').value,roles:['buyer','approver','admin']});notice('通用规则已发布，旧引用将失效。');
}));
$('new-proposal').addEventListener('click',guarded(async()=>{
  await api('/proposals','POST',{turn_id:activeRun||crypto.randomUUID(),idempotency_key:crypto.randomUUID()});await proposals();
}));
async function proposals(){
  const rows=await api('/proposals');$('proposals').replaceChildren();
  for(const row of rows){
    const article=card($('proposals'),'synthetic:no_op · '+row.status,'申请人 '+row.actor+'\n动作摘要 '+row.digest,row.id);
    if(row.status==='draft'&&row.actor===identity.id){
      article.append(button('获取确认凭据',async()=>{const value=await api('/proposals/'+row.id+'/challenge','POST');tickets.set(row.id,value.confirmation);await proposals();}));
      if(tickets.has(row.id))article.append(button('我确认此合成空操作并送审',async()=>{await api('/proposals/'+row.id+'/confirm','POST',{confirmation:tickets.get(row.id),turn_id:row.turn});tickets.delete(row.id);await proposals();}));
    }
    if(row.status==='pending'&&row.actor!==identity.id&&['admin','approver'].includes(identity.role)){
      for(const [label,decision] of [['批准（仅模拟）','approve'],['拒绝','reject']])article.append(button(label,async()=>{await api('/proposals/'+row.id+'/decision','POST',{decision});await proposals();}));
    }
  }
}
$('feedback-form').addEventListener('submit',guarded(async()=>{
  await api('/feedback','POST',{run_id:$('feedback-run').value,rating:$('rating').value,note:$('feedback-note').value});await feedback();
}));
async function feedback(){
  await orderCases();
  const rows=await api('/feedback');$('feedback-items').replaceChildren();
  for(const row of rows){
    const article=card($('feedback-items'),row.review+' / '+row.evaluation,JSON.stringify(JSON.parse(row.payload),null,2),row.id);
    if(row.actor!==identity.id&&row.review==='pending'&&['admin','approver'].includes(identity.role)){
      for(const [label,decision] of [['审核通过','approve'],['驳回','reject']])article.append(button(label,async()=>{await api('/feedback/'+row.id+'/review','POST',{decision});await feedback();}));
    }
    if(identity.role==='admin'){
      article.append(button('运行确定性轨迹评测',async()=>{await api('/feedback/'+row.id+'/evaluate','POST');await feedback();}));
      if(row.review==='approved'&&row.evaluation==='passed')article.append(button('导出脱敏案例',async()=>{$('export-output').textContent=JSON.stringify(await api('/feedback/'+row.id+'/export','POST'),null,2);}));
    }
  }
}
async function audit(){const rows=await api('/audit');$('audit-items').replaceChildren();for(const row of rows)card($('audit-items'),row.action,row.actor+' → '+row.object_id+'\n'+row.detail,new Date(row.created*1000).toLocaleString());}
$('refresh-audit').addEventListener('click',guarded(audit));$('refresh-feedback').addEventListener('click',guarded(feedback));
refreshIdentity().catch(error=>notice(error.message));
const vnPath='/vn2/proposals', vnTickets=new Map();
const vnNames={draft:'待确认',pending:'待独立审批',approved:'待第三人执行',rejected:'已拒绝',simulated:'模拟完成',expired:'已过期',executing:'执行中',unknown:'结果待核对',failed_confirmed:'已确认失败'};
let vnEnabled=false, vnBusy=false, vnSelected='', vnPlan=null, vnRequest=null;

let vnPolicyOwner=null, vnPolicySerial=0;

function vnOverview(rows){
  const box=$('vn-overview');box.replaceChildren();
  const counts=Object.fromEntries(Object.keys(vnNames).map(k=>[k,0]));
  for(const row of rows)if(Object.hasOwn(counts,row.status))counts[row.status]++;
  const groups=node('div','','vn-kpis');
  for(const [label,value] of [
    ['待确认',counts.draft],['待审批',counts.pending],['待执行',counts.approved],
    ['模拟完成',counts.simulated],['待核对',counts.unknown],['执行中',counts.executing]
  ])groups.append(node('div',label+' '+value,'vn-kpi'));
  box.append(node('h3','补货决策概览'),node('p','仅统计当前身份可见的最近 '+rows.length+' 条提案（最多 50 条）。','muted'),groups);
  if(counts.unknown)box.append(node('p','异常提示：存在结果待核对的模拟执行，禁止重复提交，需独立执行人核对。','vn-warning'));
  if(counts.failed_confirmed)box.append(node('p','已确认失败 '+counts.failed_confirmed+' 条；请查看相关回执。','vn-warning'));
  if(!rows.length)box.append(node('p','暂无提案，不能据此判断整体业务状态。','muted'));
}
const vnRiskNames={
  cost_increase:'候选总损失高于基线',
  fill_unavailable:'满足率缺失，无法判断服务质量',
  service_drop:'候选满足率下降超过 2 个百分点',
  lost_units_increase:'候选缺货件数增加'
};
function vnPolicyVisual(parent,r){
  const a=r.baseline,b=r.candidate;
  const chart=node('div','','vn-chart');
  const maxCost=Math.max(1,Number(a.total_cost),Number(b.total_cost));
  function bar(label,value,max,display){
    const row=node('div','','vn-bar');
    row.append(node('span',label+' · '+display));
    if(value!==null){
      const meter=document.createElement('meter');
      meter.min=0;meter.max=max;meter.value=value;meter.setAttribute('aria-label',label+' '+display);
      row.append(meter);
    }
    chart.append(row);
  }
  chart.append(node('h4','成本与服务对比'));
  for(const [label,m] of [['基线',a],['候选',b]]){
    bar(label+'总损失',Number(m.total_cost),maxCost,m.total_cost+' EUR');
    bar(label+'满足率',m.fill_rate,1,m.fill_rate===null?'不可用':(m.fill_rate*100).toFixed(2)+'%');
  }
  parent.append(chart);
  const risk=node('section','','vn-risks');
  risk.append(node('h4','策略风险提示'));
  if(r.alerts.length)for(const code of r.alerts)risk.append(node('p',vnRiskNames[code]||code,'vn-warning'));
  else risk.append(node('p','本次未触发预设风险提示；不代表策略已通过独立验收。','muted'));
  risk.append(node('p','提示仅针对当前同窗代理模拟；2 个百分点为展示阈值，不是审批或策略晋升依据。','muted'));
  parent.append(risk);
}
function vnPolicyReset(){
  $('vn-overview').replaceChildren();
  vnPolicySerial++;vnPolicyOwner=null;
  for(const id of ['vn-baseline','vn-candidate','vn-policy-window','vn-policy-results'])$(id).replaceChildren();
  $('vn-policy-compare').disabled=true;
}
async function vnPolicyOptions(){
  if(vnPolicyOwner===identity)return;
  const who=identity;
  const data=await api('/vn2/strategy-options');
  if(who!==identity)return;
  for(const id of ['vn-baseline','vn-candidate']){
    const sel=$(id);sel.replaceChildren();
    for(const c of data.candidates){
      const opt=node('option',c.candidate_id);opt.value=c.candidate_id;sel.append(opt);
    }
  }
  $('vn-baseline').value='naive_ma8_cov3_sf0';$('vn-candidate').value='ma13_cov3_sf0';
  const win=$('vn-policy-window');win.replaceChildren();
  for(const w of data.windows){
    const opt=node('option',w.window_id+' · '+w.split);opt.value=String(w.window_start);win.append(opt);
  }
  $('vn-policy-compare').disabled=!win.options.length;vnPolicyOwner=who;
}
$('vn-policy-form').addEventListener('change',()=>{
  vnPolicySerial++;$('vn-policy-results').replaceChildren();
  $('vn-policy-compare').disabled=!$('vn-policy-window').options.length;
});
$('vn-policy-form').addEventListener('submit',guarded(async()=>{
  const who=identity, serial=++vnPolicySerial, box=$('vn-policy-results'), compare=$('vn-policy-compare');
  compare.disabled=true;box.replaceChildren(node('p','正在读取授权历史并对比两种策略…','muted'));
  const params=new URLSearchParams({baseline_id:$('vn-baseline').value,candidate_id:$('vn-candidate').value,
    window_start:$('vn-policy-window').value});
  try{
    const r=await api('/vn2/strategy-comparison?'+params);
    if(who!==identity||serial!==vnPolicySerial)return;
    box.replaceChildren();
    const percent=v=>v===null?'不可用':(v*100).toFixed(2)+'%';
    const metric=v=>v===null?'不可用':Number(v).toFixed(3);
    const d=r.delta, a=r.baseline,b=r.candidate;
    const result=card(box,'同窗策略对照 · '+r.window_id,
      '来源 '+r.source_data_origin+' · '+r.split+'\n同一初始库存 '+a.initial_on_hand_total+' 件 · 代理需求 '+a.demand_total+' 件\n'+r.note);
    vnPolicyVisual(result,r);
    for(const [label,m] of [['基线',a],['候选',b]]){
      result.append(node('h4',label+' · '+m.candidate_id),
        node('p','总损失 '+m.total_cost+' EUR · 持有 '+m.holding_cost+' · 缺货 '+m.lost_cost+' EUR\n'+
          '满足率 '+percent(m.fill_rate)+' · 缺货 '+m.lost_units+' 件 · 期末库存 '+m.ending_units+' 件\n'+
          '预测 WAPE '+percent(m.wape)+' · MAE '+metric(m.mae)+' 件'));
    }
    result.append(node('h4','候选 − 基线'),node('p','总损失差 '+d.total_cost+' EUR · 满足率差 '+
      (d.fill_rate_pp===null?'不可用':d.fill_rate_pp.toFixed(2)+' 个百分点')+' · 缺货差 '+d.lost_units+' 件 · 期末库存差 '+d.ending_units+' 件'));
  }catch(error){
    if(who===identity&&serial===vnPolicySerial)box.replaceChildren(node('p','无法对比：'+error.message,'muted'));
  }finally{if(who===identity&&serial===vnPolicySerial)compare.disabled=false;}
}));
function vnReset(){
  vnPolicyReset();
  $('case-items').replaceChildren();
  vnTickets.clear();vnSelected='';vnPlan=null;vnRequest=null;vnEnabled=false;
  for(const id of ['vn-detail','vn-plan','vn-list','vn-mode'])$(id).replaceChildren();
  $('vn-form').reset();$('vn-form').hidden=true;
}
function vnApplicant(){return ['buyer','admin'].includes(identity.role);}
function vnPreview(){
  const box=$('vn-plan');box.replaceChildren();
  if(!vnPlan)return;
  const {plan,turn}=vnPlan;
  const complete=plan.sample.length===plan.summary.combo_count;
  const lines=plan.sample.map(x=>({store_id:x.store_id,product_id:x.product_id,quantity:x.order_qty}));
  const item=card(box,'最近对话方案 · '+plan.summary.total_units+' 件',
    plan.candidate_id+' · '+plan.state_version+' · 展示 '+lines.length+' / '+plan.summary.combo_count+' 行\n'+
    lines.map(x=>x.store_id+' / '+x.product_id+' × '+x.quantity).join('\n'), '来源运行 '+turn);
  if(!complete||!lines.length||lines.length>100){
    item.append(node('p','明细不完整或超出限制，请缩小查询范围后再生成方案。'));return;
  }
  if(vnEnabled&&vnApplicant())item.append(button('按完整明细生成草稿（交期 1 周）',()=>vnCreate({
    turn_id:turn,state_version:plan.state_version,candidate_id:plan.candidate_id,cycle_weeks:1,lines
  })));
}
async function vnRefresh(){
  const who=identity;
  const [caps,rows]=await Promise.all([api('/capabilities'),api(vnPath)]);
  if(!who||identity!==who)return;
  vnEnabled=caps.vn2_execution==='enabled';
  $('vn-mode').textContent=vnEnabled?'模拟执行已开启 · 仅限 synthetic。请在原页面 180 秒内确认，刷新浏览器将丢失一次性凭据。':'模拟执行已关闭 · 可查看记录。启用需服务端配置 VN2_EXECUTION_ENABLED。';
  $('vn-form').hidden=!vnEnabled||!vnApplicant();
  vnPreview();
  vnOverview(rows);
  try{await vnPolicyOptions();}catch(error){
    if(who===identity)$('vn-policy-results').replaceChildren(node('p','策略选项暂不可用：'+error.message,'muted'));
  }
  if(who!==identity)return;
  const list=$('vn-list');list.replaceChildren();
  if(!rows.length)list.append(node('p','当前身份暂无可见提案。','muted'));
  for(const r of rows){
    const b=button('',()=>vnOpen(r.id));b.className='vn-row';
    b.append(node('strong',vnNames[r.status]||r.status),node('span',r.actor+' · '+r.state_version),
      node('span',new Date(r.created*1000).toLocaleString()+' · '+r.id.slice(0,8)),node('strong',r.expected_cost+' EUR'));
    list.append(b);
  }
  if(vnSelected)await vnOpen(vnSelected);
}
async function vnOpen(id){
  const who=identity;vnSelected=id;
  const r=await api(vnPath+'/'+encodeURIComponent(id));
  if(who!==identity||vnSelected!==id)return;
  const box=$('vn-detail');box.replaceChildren();
  const result=r.execution?.result;
  const article=card(box,(vnNames[r.status]||r.status)+' · 预计 '+r.expected_cost+' EUR',
    '申请人 '+r.actor+' · 审批人 '+(r.approver||'待定')+'\n'+r.state_version+' · '+r.candidate_id+' · 交期 '+r.cycle_weeks+' 周\n'+
    r.lines.map(x=>x.store_id+' / '+x.product_id+' × '+x.quantity+' 件').join('\n'),
    '提案 '+r.id+' · SHA256 '+r.digest);
  if(r.status!=='draft')vnTickets.delete(id);
  if(r.timeline?.length){
    const log=node('details','');
    log.append(node('summary','审计轨迹 · '+r.timeline.length+' 条'));
    for(const e of r.timeline)log.append(node('div',new Date(e.created*1000).toLocaleString()+' · '+e.actor+' · '+e.action));
    article.append(log);
  }
  if(result){
    article.append(node('h3','模拟结算 '+result.cost+' EUR · '+result.total_units+' 件'),
      node('p',result.lines.map(x=>x.store_id+' / '+x.product_id+' · 单价 '+x.unit_price+' EUR · 含行费 '+x.line_cost+' EUR · 第 '+x.scheduled_arrival_week+' 周到货').join('\n')),
      node('div','synthetic · '+result.cost_source+' · 仅订单费用，不含持有和缺货损失。','muted'));
  }

  if(r.status==='simulated'){
    const review=node('section','','vn-review');
    article.append(review);
    try{
      const receipt=await api(vnPath+'/'+encodeURIComponent(id)+'/receipt');
      if(who!==identity||vnSelected!==id||!review.isConnected)return;
      review.append(node('h3','决策回执与效果复盘'),
        node('p','预计订单金额 '+receipt.expected_order_cost+' EUR · 模拟结算 '+receipt.settled_order_cost+
          ' EUR · 金额差 '+receipt.order_cost_delta+' EUR'),
        node('div','执行 '+receipt.execution_id+' · '+receipt.state_version,'muted'),
        node('p',receipt.sensitivity.scope,'muted'),
        node('p',receipt.sensitivity.objective+'；情景损失与订单金额分开计算。','muted'));
      for(const w of receipt.sensitivity.windows){
        const percent=v=>(v*100).toFixed(2)+'%';
        const parts=b=>'持有 '+b.holding+' / 缺货 '+b.lost_sales+' / 行费 '+b.ordering+' EUR';
        review.append(node('h4',w.window_id==='synthetic-demand-8'?'假设每行需求 8 件':'假设每行需求 16 件'),
          node('p','候选情景损失 '+w.candidate_total+' EUR · 基线 '+w.baseline_total+
            ' EUR · 差额 '+w.cost_delta+' EUR\n候选填充率 '+percent(w.candidate_fill_rate)+
            ' · 基线 '+percent(w.baseline_fill_rate)+'\n候选 '+parts(w.candidate_cost_breakdown)+
            '\n基线 '+parts(w.baseline_cost_breakdown)));
      }
    }catch(error){
      if(who===identity&&vnSelected===id&&review.isConnected)
        review.append(node('p','复盘暂不可用：'+error.message,'muted'));
    }
    if(who!==identity||vnSelected!==id||!review.isConnected)return;
  }
  if(r.status==='unknown')article.append(node('p','结果待核对，禁止再次下单。请由独立执行人核对执行记录。'));
  const act=(label,action,body)=>article.append(button(label,()=>vnPost('/'+encodeURIComponent(id)+'/'+action,body)));
  if(!vnEnabled)return;
  if(r.status==='simulated'&&r.actor===identity.id&&vnApplicant()){
    article.append(button('标记有用并创建合成案例',async()=>{
      const who=identity;
      await api('/vn2/cases','POST',{proposal_id:r.id});
      if(identity!==who)return;
      showPanel('feedback');await feedback();
    }));
  }
  if(r.status==='draft'&&r.actor===identity.id){
    const ticket=vnTickets.get(id);
    if(ticket)act('确认金额并送审','confirm',{confirmation:ticket,turn_id:r.turn});
    else article.append(node('p','此页面无确认凭据。请在原页面确认或待过期后重新创建。'));
  }
  if(r.status==='pending'&&r.actor!==identity.id&&['approver','admin'].includes(identity.role)){
    act('批准并预留模拟预算','approve',{digest:r.digest});act('拒绝提案','reject',{digest:r.digest});
  }
  if(r.status==='approved'&&![r.actor,r.approver].includes(identity.id)&&['executor','admin'].includes(identity.role))
    act('执行合成补货','execute',{digest:r.digest});
}
async function vnPost(suffix,body){
  if(vnBusy||!vnEnabled)return;
  const who=identity;vnBusy=true;
  try{
    const r=await api(vnPath+suffix,'POST',body);
    if(who!==identity)return;
    if(r.confirmation)vnTickets.set(r.id,r.confirmation);
    vnSelected=r.id;vnRequest=null;
    await vnRefresh();
  }finally{vnBusy=false;}
}
function vnCreate(input){
  const key=JSON.stringify(input);
  if(vnRequest?.key!==key)vnRequest={key,body:{turn_id:crypto.randomUUID(),...input,idempotency_key:crypto.randomUUID()}};
  return vnPost('',vnRequest.body);
}
$('vn-form').addEventListener('submit',guarded(()=>vnCreate({
  state_version:'derived-asof-'+$('vn-week').value,cycle_weeks:Number($('vn-cycle').value),
  lines:[{store_id:$('vn-store').value.trim(),product_id:$('vn-product').value.trim(),quantity:Number($('vn-qty').value)}]
})));
$('vn-refresh').addEventListener('click',guarded(vnRefresh));

async function orderCases(){
  const who=identity, box=$('case-items');
  box.replaceChildren();
  if(!who||!['buyer','approver','admin'].includes(who.role))return;
  const [rows,caps]=await Promise.all([api('/vn2/cases'),api('/capabilities')]);
  if(who!==identity)return;
  const names={draft:'待审核',reviewed:'待验证',verified:'待发布',published:'已发布',
    verification_failed:'验证未通过',review_rejected:'审核驳回',promotion_rejected:'发布驳回',revoked:'已撤销'};
  box.replaceChildren();
  if(!rows.length)box.append(node('p','暂无可见的合成案例。','muted'));
  for(const r of rows){
    const c=r.context_snapshot, gate=r.verification;
    const item=card(box,names[r.status]+' · '+r.title,
      r.created_by+' · '+r.policy_version+' · 第 '+r.as_of_week+' 周 · '+c.line_count+' 行 / '+c.units+' 件\n'+
      '提案 '+c.proposal_id+'\n审核人 '+(r.review.reviewer||'待定')+' · 验证人 '+(r.verified_by||'待定'),
      '案例 '+r.case_id+' · v'+r.version);
    if(r.fill_rate)item.append(node('p','场景平均满足率（方案 / 基线） '+[r.fill_rate.candidate,r.fill_rate.baseline].map(v=>(v*100).toFixed(2)+'%').join(' / ')));
    if(gate?.paired_cost){
      const p=gate.paired_cost;
      item.append(node('p','两情景合计损失（方案 / 基线） '+p.candidate_total+' / '+p.baseline_total+' EUR · 差额 '+p.delta+' EUR'));
      for(const w of p.per_window)item.append(node('div',w.window_id+' · '+w.candidate_total+' / '+w.baseline_total+' EUR','muted'));
    }
    if(gate?.reasons?.length)item.append(node('p',gate.reasons.join(' · ')));
    if(r.revocation.reason||r.rejection.reason)item.append(node('p',r.revocation.reason||r.rejection.reason));
    if(r.status==='published')item.append(button('查看知识引用',async()=>{
      const result=await api('/knowledge/search','POST',{query:r.title,strategy:'lexical',top_k:10});
      if(identity!==who)return;
      const hit=result.hits.find(h=>h.id===r.promotion.doc_id);
      notice(!result.abstain&&hit?'已检索到 ['+hit.id+'] · v'+hit.version:'当前前十条无可用引用。');
    }));
    if(caps.vn2_execution!=='enabled')continue;
    const add=(label,action)=>item.append(button(label,async()=>{
      let reason='';
      if(['reject','revoke'].includes(action)){
        reason=window.prompt('填写原因（不要包含个人信息或凭据）')?.trim();
        if(!reason)return;
      }
      await api('/vn2/cases/'+encodeURIComponent(r.case_id),'POST',{action,reason});
      if(identity===who)await orderCases();
    }));
    if(who.id!==r.created_by&&['admin','approver'].includes(who.role)){
      if(r.status==='draft')add('审核通过','approve');
      if(['draft','verified'].includes(r.status))add('驳回案例','reject');
      if(r.status==='reviewed')add('验证配对证据','verify');
      if(r.status==='verified'&&who.role==='admin')add('发布合成案例到知识库','publish');
    }
    if(r.status==='published'&&who.role==='admin')add('撤销案例','revoke');
  }
}

// P7D 采购决策（synthetic）面板：仅调用只读 POST /api/procurement/options，独立状态，不读写 vn* 状态。
const procPath='/procurement/options';
let procOwner=null, procBusy=false, procRevision=0;
const procStrategyNames={min_unit_price:'最低单价',fastest_delivery:'最快交付',history_stability:'历史稳定',multi_constraint:'多约束拆单'};
const procReasonNames={supplier_frozen:'供应商冻结',quote_expired:'报价过期',below_moq:'低于MOQ',exceeds_max_qty:'超出单笔上限',exceeds_capacity:'超出周产能',exceeds_deadline:'超出期限',over_budget:'超出预算',no_feasible_candidate:'无可行候选',insufficient_history:'历史样本不足',concentration_cap_unreachable:'集中度上限不可达',concentration_cap_or_capacity_unmet:'集中度/产能不足',infeasible_after_split:'拆单后不可行'};
function procReasonLabel(code){const text=procReasonNames[code];return text?text+' ('+code+')':code;}
function procClear(){
  procRevision++;
  for(const id of ['proc-summary','proc-table-wrap','proc-excluded'])$(id).replaceChildren();
}
function procReset(){
  procClear();procBusy=false;$('proc-submit').disabled=false;
  $('proc-meta').textContent='';$('proc-form').reset();
}
$('proc-form').addEventListener('input',()=>{
  procClear();
  $('proc-meta').textContent='条件已更改，请重新生成方案。';
});
function procComparison(parent,result){
  const c=result.comparison;
  if(!c?.baseline)return;
  const describe=p=>procStrategyNames[p.strategy]+' · '+p.total_cost_eur+' EUR · '+p.max_lead_time_days+' 天';
  const title='满足占比上限的策略 '+c.within_cap_count+' / '+result.plan_count;
  let detail='本次最低总成本　'+describe(c.baseline);
  if(!c.within_cap){
    detail+='\n本次没有满足占比上限的策略，无法计算差额。';
  }else if(c.baseline.strategy===c.within_cap.strategy){
    detail+='\n该策略已满足上限，无需增加模拟成本。';
  }else{
    const days=c.lead_delta_days;
    const lead=days===0?'交期不变':'交期'+(days>0?'延长 ':'缩短 ')+Math.abs(days)+' 天';
    detail+='\n上限内最低总成本　'+describe(c.within_cap);
    detail+='\n相比本次最低总成本，'+(c.cost_delta_eur==='0.00'?'成本相同':'多 '+c.cost_delta_eur+' EUR')+'，'+lead+'。';
  }
  card(parent,title,detail,'仅比较本次生成的可行策略。同价时优先交期短的策略，多个策略可能对应同一分配。');
}
function procRenderTable(plans){
  const wrap=$('proc-table-wrap');wrap.replaceChildren();
  const table=document.createElement('table');table.className='proc-table';
  const head=document.createElement('thead'),headRow=document.createElement('tr');
  for(const [label,cls] of [['策略',''],['供应商（数量）',''],['总成本 EUR','num'],['交期（天）','num'],['预计准时率','num'],['单家最高占比（金额 / 件数）','num'],['策略可行','']])headRow.append(node('th',label,cls));
  head.append(headRow);table.append(head);
  const body=document.createElement('tbody');
  for(const plan of plans){
    const row=document.createElement('tr');
    row.append(node('td',procStrategyNames[plan.strategy]||plan.strategy),
      node('td',plan.lines.map(line=>line.supplier_id+' × '+line.qty).join('\n')),
      node('td',plan.total_cost_eur,'num'),
      node('td',String(plan.max_lead_time_days),'num'),
      node('td',plan.expected_on_time_rate==null?'—（样本不足）':(Number(plan.expected_on_time_rate)*100).toFixed(2)+'%','num'),
      node('td',[plan.supplier_concentration,plan.quantity_concentration].map(rate=>rate==null?'—':(Number(rate)*100).toFixed(2)+'%').join(' / ')+(plan.concentration_within_cap===false?' · 超上限':''),'num '+(plan.concentration_within_cap?'proc-ok':'proc-warn')),
      node('td',plan.feasible?'是':'否',plan.feasible?'proc-ok':'proc-warn'));
    body.append(row);
  }
  table.append(body);wrap.append(table);
}
function procRender(result){
  $('proc-meta').textContent='产品 '+result.product_id+'（'+result.product_group+'）· 需求 '+result.demand.quantity+' 件 / 期限 '+result.demand.deadline_days+' 天 · as_of '+result.as_of_date+' · 预算 '+(result.budget_eur?result.budget_eur+' EUR':'未约束')+' · 集中度上限 '+result.concentration_cap+' · 数据口径 '+result.data_origin;
  const summary=$('proc-summary');summary.replaceChildren();
  procComparison(summary,result);
  const missing=Object.keys(result.missing_strategies||{});
  const article=card(summary,'可行方案 '+result.plan_count+' 个 · 最低期望 '+result.minimum_expected_plans+' 个',
    '状态 '+result.status+' · writes='+result.writes+' · preview_only='+result.preview_only+'\n'+
    (missing.length?'缺失策略：'+missing.map(k=>(procStrategyNames[k]||k)+' → '+procReasonLabel(result.missing_strategies[k])).join('；'):'四个策略方案均可用')+
    (result.plan_gap?.note?'\n'+result.plan_gap.note:''),
    'synthetic · '+result.data_origin+' · 规则 '+result.evidence?.rule_version+' · SHA256 '+String(result.evidence?.catalog_digest||'').slice(0,16)+'…');
  article.append(node('p',result.synthetic_note||'合成数据口径。'));
  procRenderTable(result.plans||[]);
  const excluded=$('proc-excluded');excluded.replaceChildren();
  const entries=result.excluded||[];
  const summaryRows=Object.entries(result.exclusion_summary||{});
  const exArticle=card(excluded,'不可行排除 '+entries.length+' 条',
    entries.length?entries.map(item=>item.supplier_id+' / '+item.quote_id+' → '+item.reasons.map(procReasonLabel).join('、')).join('\n'):'无被排除报价。',
    '排除汇总 '+(summaryRows.length?summaryRows.map(([k,v])=>procReasonLabel(k)+' × '+v).join(' · '):'无'));
  exArticle.classList.add('proc-excluded-row');
}
$('proc-form').addEventListener('submit',guarded(async()=>{
  if(!identity){notice('请先登录后再查询采购方案。');return;}
  if(procBusy)return;
  const who=identity;
  const revision=procRevision;
  const payload={product_id:$('proc-product').value.trim(),quantity:Number($('proc-qty').value),deadline_days:Number($('proc-deadline').value),as_of_date:$('proc-asof').value.trim()};
  payload.concentration_cap=$('proc-cap').value.trim();
  if(Number(payload.concentration_cap)<=0){notice('单一供应商占比上限必须大于 0。');return;}
  const budget=$('proc-budget').value.trim();if(budget)payload.budget_eur=budget;
  procBusy=true;$('proc-submit').disabled=true;$('proc-meta').textContent='正在计算合成采购方案…';
  try{
    const result=await api(procPath,'POST',payload);
    if(who!==identity||revision!==procRevision)return;
    procRender(result);notice();
  }catch(error){
    if(who!==identity||revision!==procRevision)return;
    procClear();
    $('proc-meta').textContent='';notice('采购方案查询失败：'+error.message);
  }finally{if(who===identity){procBusy=false;$('proc-submit').disabled=false;}}
}));
