'use strict';
const $ = (id) => document.getElementById(id);
const defaults = {object:'welding_workpiece',selection:'face',face:'z_plus',edge:'x_plus__z_plus',begin:0,end:1,offset:.03,clearance:.05,step:.005,speed:.02,scaling:.05,roll:0,orientation_mode:'auto',tilt:0,tilt_direction:0,max_tilt:45,orientation_timeout:null};
const faceNames = {z_plus:'Верхняя грань · Z+',z_minus:'Нижняя грань · Z−',x_plus:'Ближняя грань · X+',x_minus:'Дальняя грань · X−',y_plus:'Боковая грань · Y+',y_minus:'Боковая грань · Y−'};
const axisName = (s) => s.replace('_plus','+').replace('_minus','−').toUpperCase();
const faceLabel = (id) => faceNames[id] || `Грань ${id}`;
const seamLabel = (id) => geometry?.seams?.find(s=>s.id===id)?.label || faceLabel(id);
const robotName = () => state?.robot_profile?.real ? 'JAKA ZU12' : 'UR10';
let selection='face', token='', lastSequence=0, state=null, geometry=null, geometryTimer=null, geometryVersion=0;
let geometryLoading=false, pendingWorkpiece=null;
let busy=false, polling=false, logLines=0, toastTimer=null, objectSignature='', serverConnected=false;
let yaw=.75, pitch=.48, zoom=1, dragging=null, dragMoved=false;
let sceneFraming=null, scannerAvailable=false, robotAvailable=false, lastRobotSignature='';
let focusWorkpiece=false,hoverSeam=null;
const SVG_NS='http://www.w3.org/2000/svg';
const seamPicker=document.createElement('div');seamPicker.className='field-block seam-picker';
seamPicker.innerHTML='<label class="field-label" for="seam-filter">Швы детали</label><select id="seam-filter"><option value="top">Верхняя поверхность</option><option value="all">Все поверхности</option></select><div id="seam-list" class="seam-list" aria-label="Выбор шва"></div><p class="help-text" id="seam-help">Выберите контур в списке или на модели. Затем задайте участок и постройте план.</p>';
$('face').closest('.field-block').after(seamPicker);
const focusButton=document.createElement('button');focusButton.id='focus-workpiece';focusButton.className='view-button';focusButton.textContent='Деталь крупно';focusButton.type='button';document.querySelector('.viewport-toolbar').prepend(focusButton);
$('object').options[0].textContent='Модель детали';
$('workpiece-shape').add(new Option('Текущая CAD-модель','cad'));
function visibleSeams(){return (geometry?.seams||[]).filter(s=>$('seam-filter').value==='all'||s.normal[2]>.5);}
function pickSeam(id){
  if(isLocked()||!geometry?.seams?.some(seam=>seam.id===id))return;
  selection='face';$('face').value=id;
  for(const key of ['begin','begin-number'])$(key).value=0;
  for(const key of ['end','end-number'])$(key).value=100;
  hoverSeam=null;changed();renderSeams();
}
function renderSeams(){
  const list=$('seam-list');list.replaceChildren();
  const seams=visibleSeams();
  seams.forEach((seam,index)=>{
    const button=document.createElement('button');button.type='button';button.className='seam-card';
    button.setAttribute('aria-pressed',String(selection==='face'&&$('face').value===seam.id));button.dataset.seam=seam.id;button.disabled=isLocked();
    button.setAttribute('aria-label',`${seamLabel(seam.id)}, ${Math.round(seam.length_m*1000)} мм`);
    const number=document.createElement('span');number.className='seam-number';number.textContent=String(index+1);
    const description=document.createElement('span');const title=document.createElement('strong');title.textContent=seamLabel(seam.id);
    const length=document.createElement('small');length.textContent=`${Math.round(seam.length_m*1000)} мм · ${seam.kind==='weld'?'сварной шов':seam.kind==='hole'?'внутренний шов':'внешний контур'}`;
    description.append(title,length);button.append(number,description);
    button.onclick=()=>pickSeam(seam.id);button.onmouseenter=()=>{hoverSeam=seam.id;draw();};button.onmouseleave=()=>{hoverSeam=null;draw();};list.append(button);
  });
  $('seam-help').textContent=seams.length?'Выберите контур в списке или нажмите его линию на модели. Для части шва задайте начало и конец ниже.':'Нет контуров на этой поверхности. Выберите «Все поверхности».';
}

function notify(message,error=false){
  $('toast').textContent=message;$('toast').classList.toggle('error',error);$('toast').hidden=false;
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,error?8000:4000);
}
async function api(path,data){
  const response=await fetch(path,data===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json','X-Weld-Token':token},body:JSON.stringify(data)});
  const result=await response.json();if(!response.ok)throw new Error(result.error||`Ошибка ${response.status}`);return result;
}
function readSettings(){
  const face=$('face').value,edge=$('edge').value;
  return {object:$('object').value,selection,
    face:selection==='face'?face:face||defaults.face,
    edge:selection==='edge'?edge:edge||defaults.edge,
    begin:Number($('begin-number').value)/100,end:Number($('end-number').value)/100,
    speed:Number($('speed').value)/1000,offset:Number($('offset').value)/1000,
    clearance:Number($('clearance').value)/1000,step:Number($('step').value)/1000,
    scaling:Number($('scaling').value)/100,roll:Number($('roll').value),orientation_mode:$('orientation-mode').value,
    tilt:Number($('tilt').value),tilt_direction:Number($('tilt-direction').value),max_tilt:Number($('max-tilt').value),orientation_timeout:$('orientation-timeout').value===''?null:Number($('orientation-timeout').value)};
}
function validSettings(){const s=readSettings();return Boolean(s[s.selection])&&$('settings-form').checkValidity()&&s.begin<s.end&&s.begin>=0&&s.end<=1&&s.tilt<=s.max_tilt&&(s.orientation_timeout===null||s.orientation_timeout===0||s.orientation_timeout>=5);}
function applySettings(settings){
  const s={...defaults,...settings};selection=s.selection==='edge'?'edge':'face';
  for(const key of ['face','edge']){
    $(key).value=s[key];
    if(!$(key).value)$(key).value=$(key).options[0]?.value||defaults[key];
  }
  for(const key of ['begin','end']){$(key).value=s[key]*100;$(key+'-number').value=s[key]*100;}
  for(const key of ['speed','offset','clearance','step'])$(key).value=Math.round(s[key]*1000*100)/100;
  $('scaling').value=s.scaling*100;$('roll').value=s.roll;
  $('orientation-mode').value=s.orientation_mode;
  for(const key of ['tilt','tilt_direction','max_tilt','orientation_timeout'])$(key.replaceAll('_','-')).value=s[key]??'';
  if([...$('object').options].some(o=>o.value===s.object))$('object').value=s.object;
  changed();
}
function changed(){
  $('orientation-hint').textContent=$('orientation-mode').value==='auto'?'Проверяем наклоны и повороты в пределах заданного угла. Только полный маршрут с возвратом разрешает движение.':'Используются заданные наклон, направление и поворот. Конец горелки остаётся на заданном пути.';
  $('mode-face').classList.toggle('selected',selection==='face');$('mode-edge').classList.toggle('selected',selection==='edge');
  $('face').hidden=selection!=='face';$('edge').hidden=selection!=='edge';
  const s=readSettings();
  $('orientation-timeout').placeholder=s.orientation_mode==='auto'&&s.selection==='face'&&s.face==='seam_tee_base_front'
    ?'Все варианты':'120';
  $('scaling-value').textContent=`${$('scaling').value}%`;
  const highSpeed=s.scaling>0.5;
  $('scaling-warning').hidden=!highSpeed;
  $('scaling-value').classList.toggle('high-speed',highSpeed);
  $('range-fill').style.left=`${Math.min(100,Math.max(0,s.begin*100))}%`;
  $('range-fill').style.width=`${Math.max(0,(s.end-s.begin)*100)}%`;
  $('selection-title').textContent=selection==='face'?seamLabel(s.face):`Ребро ${s.edge.split('__').map(axisName).join(' / ')}`;
  if(geometry)renderSeams();
  try{localStorage.setItem('weld-studio-settings',JSON.stringify({...s,version:2}));}catch{}
  if(geometry)draw();
  clearTimeout(geometryTimer);geometryTimer=setTimeout(refreshGeometry,130);updateControls();
}
function clearGeometry() {
  geometry=null;sceneFraming=null;
  $('scene-svg').replaceChildren();renderSeams();
  $('model-source').textContent='Ожидаем заготовку из MoveIt';
  $('scene-view-label').textContent='ОЖИДАНИЕ';
}
async function refreshGeometry(){
  if(!token)return;
  if(geometryLoading)return;
  geometryLoading=true;
  const settings=readSettings(),requestKey=JSON.stringify(settings),requestSignature=objectSignature;
  const requested={...(validSettings()?settings:defaults),object:settings.object,selection:settings.selection,
                   face:settings.face||defaults.face,edge:settings.edge||defaults.edge};
  const version=++geometryVersion;
  try{const result=await api('/api/geometry',requested);
      if(version!==geometryVersion||JSON.stringify(readSettings())!==requestKey)return;
      if(pendingWorkpiece&&(result.scene_generation??-1)<pendingWorkpiece.scene_generation)return;
      if(result.source==='awaiting_scene'){clearGeometry();return;}
      if(pendingWorkpiece&&result.source!=='moveit')return;
      pendingWorkpiece=null;
      const oldShape=geometry?JSON.stringify(geometry.faces.map(f=>f.vertices)):null;
      if(geometry?.preset!==result.preset&&result.seams?.some(seam=>seam.kind==='weld'&&seam.normal[2]<=.5)){
        $('seam-filter').value='all';
      }
      geometry=result;
      if(!result.edges.length&&selection==='edge'){
        selection='face';$('face').hidden=false;$('edge').hidden=true;
        $('mode-face').classList.add('selected');$('mode-edge').classList.remove('selected');
      }
      if(oldShape!==JSON.stringify(result.faces.map(f=>f.vertices)))sceneFraming=null;
      if(oldShape===null&&result.shape==='mesh'){focusWorkpiece=true;$('show-robot').checked=false;}
      const options=(id,items,value)=>{$(id).replaceChildren(...items.map(([key,label])=>Object.assign(document.createElement('option'),{value:key,textContent:label})));$(id).value=value;};
      options('face',(result.seams||result.faces).map(f=>[f.id,f.label||faceLabel(f.id)]),result.selected_face||readSettings().face);
      options('edge',result.edges.map(e=>[e.id,e.id]),result.selected_edge||readSettings().edge);
      $('selection-title').textContent=selection==='face'?seamLabel($('face').value):`Ребро ${$('edge').value}`;
      hoverSeam=null;renderSeams();
      $('object-shape').textContent=result.shape.toUpperCase();
      if(result.shape==='mesh'){
        const label=(state?.workpiece_catalog||[]).find(model=>model.shape===result.preset)?.label;
        const option=$('object').selectedOptions[0];if(option)option.textContent=label||result.part_name||'Деталь · CAD';
      }
      const mm=Math.round(result.length*1000).toLocaleString('ru-RU');
    $('path-length').replaceChildren(document.createTextNode(mm+' '),Object.assign(document.createElement('span'),{textContent:'мм'}));
    $('range-summary').textContent=`${Math.round((readSettings().end-readSettings().begin)*100)}% ${selection==='face'?'периметра':'ребра'} · ${mm} мм`;
    $('model-source').textContent=result.source==='last_moveit'?'Последняя геометрия MoveIt · ожидание обновления':result.source==='cached_cad'?`${result.part_name} · сохранённая CAD, ожидаем MoveIt`:result.demo?'Образец · сцена ещё не подключена':'Геометрия из сцены MoveIt';
    $('scene-view-label').textContent=result.demo?'ОБРАЗЕЦ':'LIVE GEOMETRY';draw();
  }catch(error){notify(error.message,true);}
  finally{
    geometryLoading=false;updateControls();
    if(version!==geometryVersion||JSON.stringify(readSettings())!==requestKey||objectSignature!==requestSignature){clearTimeout(geometryTimer);geometryTimer=setTimeout(refreshGeometry,0);}
  }
}
function svg(tag,attrs={},parent){const node=document.createElementNS(SVG_NS,tag);for(const [key,value]of Object.entries(attrs))node.setAttribute(key,String(value));if(parent)parent.append(node);return node;}
function updateScannerView(){
  const scan=state?.scan_progress;
  const available=Boolean(serverConnected&&scan?.state&&scan.state!=='UNAVAILABLE'&&scan.connected!==false&&
    Number.isFinite(scan.observed_unix)&&Date.now()/1000-scan.observed_unix<25);
  if(available===scannerAvailable)return;
  scannerAvailable=available;
  document.querySelector('.viewport-panel').classList.toggle('scanner-online',available);
  sceneFraming=null;
  if(geometry)draw();
}
function draw(){
  if(!geometry)return;
  const root=$('scene-svg');root.replaceChildren();
  const points=geometry.faces.flatMap(f=>f.vertices);
  const objectCenter=[0,1,2].map(i=>(Math.min(...points.map(p=>p[i]))+Math.max(...points.map(p=>p[i])))/2);
  const size=[0,1,2].map(i=>Math.max(...points.map(p=>p[i]))-Math.min(...points.map(p=>p[i])));
  const robot=scannerAvailable&&serverConnected&&state?.health?.robot?.available?state.health.robot:null;
  const showRobot=$('show-robot').checked&&robot&&!geometry.demo;
  const robotPoints=showRobot?robot.points:[];
  const framingPoints=[...points,...robotPoints.map(p=>p.position),...geometry.tool];
  const closeUp=focusWorkpiece||!scannerAvailable;
  const margin=closeUp ? .015 : .12;
  let low=[0,1,2].map(i=>Math.min(...framingPoints.map(p=>p[i]))-margin);
  let high=[0,1,2].map(i=>Math.max(...framingPoints.map(p=>p[i]))+margin);
  if(!sceneFraming||low.some((v,i)=>v<sceneFraming.low[i]-.05*sceneFraming.extent)||high.some((v,i)=>v>sceneFraming.high[i]+.05*sceneFraming.extent)){
    if(sceneFraming){low=low.map((v,i)=>Math.min(v,sceneFraming.low[i]));high=high.map((v,i)=>Math.max(v,sceneFraming.high[i]));}
    sceneFraming={low,high,center:low.map((v,i)=>(v+high[i])/2),extent:Math.max(...low.map((v,i)=>high[i]-v),closeUp ? .05 : .3)};
  }
  const {center,extent}=sceneFraming,scale=360/extent*zoom;
  $('robot-status').textContent=robot?(geometry.demo?`Поза ${robotName()} получена · ожидаем деталь в MoveIt`:`${robotName()} · текущая поза из ROS`):serverConnected?(state?.health?.robot?.reason||'Ожидаем состояние робота'):'Нет связи с панелью';
  $('robot-status').classList.toggle('live',Boolean(robot));
  const base=robot?.points[0],tip=robot?.points[robot.points.length-1];
  $('robot-position').textContent=base&&!geometry.demo?`База → центр детали: ${objectCenter.map((v,i)=>`${'XYZ'[i]} ${(v-base.position[i]).toFixed(3)}`).join('  ')} м`:'Положение робота появится после подключения ROS-сцены';
  $('robot-tool-position').textContent=tip?`${state?.robot_profile?.tip||'tool0'}: ${tip.position.map((v,i)=>`${'XYZ'[i]} ${v.toFixed(3)}`).join('  ')} м`:'';
  function camera(p){const x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];const u=Math.cos(yaw)*x-Math.sin(yaw)*y,v=Math.sin(yaw)*x+Math.cos(yaw)*y;return [u,Math.sin(pitch)*v-Math.cos(pitch)*z,Math.cos(pitch)*v+Math.sin(pitch)*z];}
  const project=p=>{const q=camera(p);return [400+q[0]*scale,285+q[1]*scale];};
  const projectString=p=>project(p).map(n=>n.toFixed(2)).join(',');
  const defs=svg('defs',{},root),glow=svg('radialGradient',{id:'ground-shadow'},defs);
  svg('stop',{offset:'0%','stop-color':'#060c14','stop-opacity':'.7'},glow);svg('stop',{offset:'100%','stop-color':'#060c14','stop-opacity':'0'},glow);
  const metal=svg('linearGradient',{id:'robot-metal',x1:'0%',y1:'0%',x2:'100%',y2:'100%'},defs);
  for(const [offset,color]of [['0%','#7e91a5'],['45%','#d6e0e8'],['100%','#647b91']])svg('stop',{offset,'stop-color':color},metal);
  svg('ellipse',{cx:400,cy:410,rx:230*zoom,ry:75*zoom,fill:'url(#ground-shadow)'},root);
  const grid=svg('g',{stroke:'#3a5872','stroke-opacity':'.24','stroke-width':'.7'},root);
  const ground=Math.min(objectCenter[2]-size[2]/2,base?.position[2]??Infinity)-.018;
  for(let i=-7;i<=7;i++){
    const delta=i*extent/5;
    const a=[[center[0]-extent*1.4,center[1]+delta,ground],[center[0]+extent*1.4,center[1]+delta,ground]];
    const b=[[center[0]+delta,center[1]-extent*1.4,ground],[center[0]+delta,center[1]+extent*1.4,ground]];
    for(const pair of [a,b])svg('polyline',{points:pair.map(projectString).join(' '),fill:'none'},grid);
  }
  const s=readSettings(),selectedFaces=selection==='face'?[geometry.selected_surface||s.face]:(geometry.edges.find(e=>e.id===s.edge)?.faces||[]);
  const light=[-.3,-.2,1];
  const drawables=[];
  for(const face of geometry.faces){
    drawables.push({depth:face.vertices.reduce((v,p)=>v+camera(p)[2],0)/face.vertices.length,render:()=>{
    const selected=selectedFaces.includes(face.id);
    const shade=.45+.4*Math.max(0,face.normal.reduce((v,n,i)=>v+n*light[i],0));
    const fill=selected?`rgb(${Math.round(160*shade+30)},${Math.round(104*shade+22)},${Math.round(58*shade+14)})`:`rgb(${Math.round(52*shade+26)},${Math.round(70*shade+30)},${Math.round(94*shade+34)})`;
    const path=(face.loops||[face.vertices]).map(loop=>'M '+loop.map(projectString).join(' L ')+' Z').join(' ');
    const selectable=selection==='face'&&geometry.seams.some(seam=>seam.id===face.id);
    const polygon=svg('path',{d:path,'fill-rule':'evenodd',fill,stroke:selected?'#d49b65':'#6b829b','stroke-width':selected?'1.5':'1','stroke-linejoin':'round',...(selectable?{tabindex:'0',role:'button','aria-label':seamLabel(face.id)}:{})},root);
    const pick=()=>{if(!selectable||dragMoved||isLocked())return;pickSeam(face.id);};
    polygon.addEventListener('click',pick);polygon.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick();}});
    svg('title',{},polygon).textContent=seamLabel(face.id);
    }});
  }
  if(showRobot){
    // Link origins come from TF. Capsules are a schematic, not collision meshes.
    for(let i=1;i<robotPoints.length;i++){
      const a=robotPoints[i-1].position,b=robotPoints[i].position;
      const width=Math.max(5,(i<5?.105:.075)*scale);
      drawables.push({depth:(camera(a)[2]+camera(b)[2])/2,render:()=>{
        const group=svg('g',{'pointer-events':'none','class':'robot-link','data-link':robotPoints[i].frame},root);
        for(const [stroke,w]of [['#162331',width+4],['url(#robot-metal)',width]])svg('polyline',{points:[a,b].map(projectString).join(' '),fill:'none',stroke,'stroke-width':w,'stroke-linecap':'round'},group);
      }});
    }
    robotPoints.slice(0,-1).forEach((point,i)=>drawables.push({depth:camera(point.position)[2]+.001,render:()=>{
      const [cx,cy]=project(point.position),radius=Math.max(4,(i<5?.067:.048)*scale);
      const group=svg('g',{'pointer-events':'none','class':'robot-joint','data-frame':point.frame},root);
      svg('circle',{cx,cy,r:radius,fill:i===0?'#263c50':'#82b7d2',stroke:'#14293c','stroke-width':2},group);
      svg('circle',{cx:cx-radius*.12,cy:cy-radius*.12,r:radius*.57,fill:i===0?'#657d93':'#5294b9',stroke:'#b6d7e7','stroke-width':1},group);
    }}));
    const b=base.position,baseRing=Array.from({length:33},(_,i)=>[b[0]+.12*Math.cos(i*Math.PI/16),b[1]+.12*Math.sin(i*Math.PI/16),b[2]]);
    svg('polyline',{points:baseRing.map(projectString).join(' '),fill:'#24384b',stroke:'#79b6d6','stroke-width':1.5,'pointer-events':'none'},root);
  }
  drawables.sort((a,b)=>a.depth-b.depth).forEach(item=>item.render());
  if(showRobot){
    const axes=svg('g',{'pointer-events':'none','class':'robot-reference'},root);
    const label=(point,text,color)=>{const [x,y]=project(point);svg('text',{x:x+10,y:y-12,fill:color,'font-size':11,'font-family':'Segoe UI, sans-serif','paint-order':'stroke',stroke:'#0c1420','stroke-width':3},axes).textContent=text;};
    label(base.position,`БАЗА ${robotName()}`,'#99c9e1');label(tip.position,state?.robot_profile?.tip||'tool0','#8ce8c9');
    const a=[base.position[0],base.position[1],ground+.003],b=[objectCenter[0],objectCenter[1],ground+.003];
    svg('polyline',{points:[a,b].map(projectString).join(' '),fill:'none',stroke:'#85b6d2','stroke-width':1.2,'stroke-dasharray':'4 5','opacity':.7},axes);
    const q=tip.orientation,[x,y,z,w]=q,n=x*x+y*y+z*z+w*w;
    const basis=[[1-2*(y*y+z*z)/n,2*(x*y+z*w)/n,2*(x*z-y*w)/n],
      [2*(x*y-z*w)/n,1-2*(x*x+z*z)/n,2*(y*z+x*w)/n],
      [2*(x*z+y*w)/n,2*(y*z-x*w)/n,1-2*(x*x+y*y)/n]];
    basis.forEach((v,i)=>svg('polyline',{points:[tip.position,tip.position.map((p,j)=>p+.1*v[j])].map(projectString).join(' '),fill:'none',stroke:['#ef7b7b','#8ed3a1','#82aefa'][i],'stroke-width':2},axes));
  }
  for(const edge of geometry.edges){
    const selected=selection==='edge'&&edge.id===s.edge;
    svg('polyline',{points:(edge.vertices||[edge.start,edge.end]).map(projectString).join(' '),fill:'none',stroke:selected?'#ffc58a':'#7a91aa','stroke-width':selected?'4':'1','stroke-opacity':selected?'1':'.35'},root);
    if(selection==='edge'){
      const hit=svg('polyline',{points:(edge.vertices||[edge.start,edge.end]).map(projectString).join(' '),fill:'none',stroke:'transparent','stroke-width':'18',tabindex:'0',role:'button','aria-label':'Ребро '+edge.id},root);
      const pick=()=>{if(dragMoved||isLocked())return;$('edge').value=edge.id;changed();};
      hit.addEventListener('click',pick);hit.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();pick();}});svg('title',{},hit).textContent=edge.id;
    }
  }
  if(selection==='face')for(const seam of visibleSeams()){
    const active=seam.id===s.face,hover=seam.id===hoverSeam;
    svg('polyline',{points:seam.vertices.map(projectString).join(' '),fill:'none',stroke:hover?'#79e5c5':active?'#ffc58a':'#91acc3','stroke-width':hover||active?'3':'1.5','stroke-opacity':hover||active?'1':'.65','pointer-events':'none'},root);
    const hit=svg('polyline',{points:seam.vertices.map(projectString).join(' '),fill:'none',stroke:'transparent','stroke-width':'12',tabindex:'0',role:'button','aria-label':seamLabel(seam.id),'data-seam-hit':seam.id},root);
    hit.onclick=()=>{if(!dragMoved)pickSeam(seam.id);};hit.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pickSeam(seam.id);}};
    svg('title',{},hit).textContent=seamLabel(seam.id);
  }
  svg('polyline',{points:geometry.seam.map(projectString).join(' '),fill:'none',stroke:'#ffc58a','stroke-width':'3','stroke-linecap':'round','stroke-linejoin':'round','pointer-events':'none'},root);
  svg('polyline',{points:geometry.tool.map(projectString).join(' '),fill:'none',stroke:'#79e5c5','stroke-width':'2.5','stroke-dasharray':'7 5','stroke-linejoin':'round','pointer-events':'none'},root);
  for(const contact of geometry.probe_contacts||[]){
    const [x,y]=projectString(contact.position_m).split(',').map(Number);
    const dot=svg('circle',{cx:x,cy:y,r:4,fill:'#ffd766',stroke:'#24384b'},root);
    svg('title',{},dot).textContent='Прощупывание по модели '+contact.station+contact.side;
    svg('text',{x:x+6,y:y-6,fill:'#ffd766','font-size':11,'pointer-events':'none'},root).textContent=contact.station+contact.side;
  }
  if(geometry.tool.length){
  const first=project(geometry.tool[0]);svg('circle',{cx:first[0],cy:first[1],r:5,fill:'#76e6c2',stroke:'#143d34','stroke-width':'3','pointer-events':'none'},root);
  const end=project(geometry.tool[geometry.tool.length-1]);svg('circle',{cx:end[0],cy:end[1],r:3,fill:'#d4ffee','pointer-events':'none'},root);
  const firstLabel=svg('text',{x:first[0]+12,y:first[1]-10,fill:'#95c7ba','font-size':'10','font-family':'Segoe UI, sans-serif','pointer-events':'none'},root);firstLabel.textContent='СТАРТ';
  }
  const caption=svg('text',{x:400,y:502,fill:'#647f98','font-size':'10','text-anchor':'middle','font-family':'Segoe UI, sans-serif','letter-spacing':'1','pointer-events':'none'},root);
  caption.textContent=`${size.map(v=>Math.round(v*1000)).join(' × ')} ММ`;
  const origin=svg('text',{x:400,y:523,fill:'#425d76','font-size':'9','text-anchor':'middle','font-family':'Consolas, monospace','pointer-events':'none'},root);
  origin.textContent=`ЦЕНТР ДЕТАЛИ · WORLD  X ${objectCenter[0].toFixed(2)}  Y ${objectCenter[1].toFixed(2)}  Z ${objectCenter[2].toFixed(2)}`;
}
function isRunning(){return state?.job?.state==='running';}
function isLocked(){return isRunning()&&state.job.mode!=='preview';}
function updateControls(){
  const h=state?.health||{},objectReady=(h.objects||[]).some(o=>o.id===$('object').value);
  const real=Boolean(state?.robot_profile?.real);
  document.title=`Weld Studio · ${robotName()}`;
  $('robot-mode').textContent=real?'REAL':'SIM';
  $('robot-name').textContent=robotName();
  $('robot-tip').textContent=`6 осей · ${state?.robot_profile?.tip||'tool0'}`;
  $('source-name').textContent=real?'JAKA SDK':'Isaac Sim';
  $('controller-name').textContent=`Контроллер ${robotName()}`;
  const marginMm = Math.round((geometry?.vertical_clearance_m ?? state?.robot_profile?.vertical_clearance_m ?? 0) * 1000);
  $('return-note').textContent = real
    ? `Подъём над столом: +${marginMm} мм для прохода и прощупывания. После прохода — подъём на 25 см.`
    : 'После прохода — возврат в сохранённую позу.';
  const canPreview=serverConnected&&h.moveit&&objectReady&&geometry?.source==='moveit'&&geometry.object_id===$('object').value&&
    geometry.scene_generation===state.scene.generation&&geometry.tool.length>0&&!pendingWorkpiece&&!isLocked()&&!busy&&validSettings();
  $('preview').disabled=!canPreview;$('plan').disabled=!(canPreview&&h.isaac&&h.feedback);$('execute').disabled=!(canPreview&&h.isaac&&h.feedback&&h.controller);
  $('stop').disabled=!isRunning()||Boolean(state?.job?.stopping)||busy;
  $('scene-start').disabled=real||busy||Boolean(state?.scene?.owned)||Boolean(h.moveit);
  $('scene-start').textContent=real?'JAKA: отдельный запуск run_real.sh':state?.scene?.owned?(h.moveit?'Сцена запущена':'Запуск сцены…'):h.moveit?'Подключено к сцене':'＋ Запустить сцену';
  $('scene-stop').hidden=!state?.scene?.owned;$('scene-stop').disabled=isRunning()||busy||state?.scene?.stopping;
  for(const element of $('settings-form').querySelectorAll('input,select,button'))element.disabled=isLocked();
  $('workpiece-shape').disabled=$('workpiece-apply').disabled=!serverConnected||!h.moveit||isLocked()||busy||Boolean(pendingWorkpiece);
  $('workpiece-apply').textContent=busy?'Подождите…':'Применить в RViz';
  const picker=$('workpiece-shape');
  for(const model of state?.workpiece_catalog||[]){
    if(![...picker.options].some(option=>option.value===model.shape)){
      picker.add(new Option(model.label,model.shape));
    }
  }
  const currentObject=(h.objects||[]).find(o=>o.id===$('object').value);
  if(pendingWorkpiece){picker.value=pendingWorkpiece.shape;}
  else if(currentObject&&!busy&&currentObject.shape){
    picker.value=currentObject.preset||(currentObject.shape==='mesh'?'cad':currentObject.shape);
    $('object-shape').textContent=currentObject.shape.toUpperCase();
  }
  if($('workpiece-shape').value==='cad')$('workpiece-apply').disabled=true;
  if($('workpiece-shape').value==='cad')$('workpiece-hint').textContent='Используется текущая модель детали в MoveIt/RViz. Выберите шов на модели или в списке ниже.';
  $('mode-edge').hidden=geometry?.shape==='mesh';
  $('reset').disabled=isLocked();
  const healthy=[h.isaac&&h.feedback,h.moveit,h.controller,objectReady];
  for(const [i,name]of ['isaac','moveit','controller','object'].entries()){$('health-'+name).textContent=healthy[i]?'✓':'○';$('health-'+name).classList.toggle('good',Boolean(healthy[i]));$('dot-'+name).classList.toggle('good',Boolean(healthy[i]));}
  $('health-count').textContent=`${healthy.filter(Boolean).length} / 4`;
  $('health-object-label').textContent=objectReady?'Объект загружен в MoveIt':'Ожидает загрузки';
  const ready=healthy.every(Boolean)&&serverConnected;
  $('connection').classList.toggle('online',serverConnected);$('connection').replaceChildren(Object.assign(document.createElement('i')),document.createTextNode(serverConnected?'Локальная связь':'Нет связи с панелью'));
  $('ready-dot').classList.toggle('good',ready&&!isRunning());
  $('ready-title').textContent=!serverConnected?'Нет связи с сервером':isRunning()?state.job.phase:!validSettings()?'Проверьте настройки':ready?'Система готова к работе':h.moveit?'Ожидание робота или заготовки':'Ожидание сцены';
  $('ready-description').textContent=isRunning()?'Состояние и журнал обновляются автоматически':ready?'Предпросмотр → планирование → выполнение':real?'Запустите драйвер JAKA и добавьте заготовку в MoveIt':'Запустите сцену и включите Play в Isaac Sim';
  $('connection-hint').textContent=ready?'Все компоненты подключены. Можно построить план.':real?'Ожидаем драйвер JAKA, состояния joint_1…joint_6 и заготовку в MoveIt.':h.moveit&&!h.isaac?'Включите Play в Isaac Sim для получения состояний суставов.':'Запустите сцену и включите воспроизведение в Isaac Sim.';
}
function renderPlanningProgress(job){
  const progress=job?.planning_progress;
  const section=$('planning-progress'),bar=$('planning-progress-bar');
  section.hidden=!progress;
  if(!progress)return;
  const {phase,completed,total,viable}=progress;
  const labels={
    prepare:'Подготовка сцены',
    search:`Проверено вариантов: ${completed} из ${total} · Подходят: ${viable}`,
    verify:`Проверка коллизий: ${completed} из ${total} этапов`,
    ready:'Маршрут построен'
  };
  let label=labels[phase];
  if(job.state==='cancelled'&&phase!=='ready')label+=' · Отменено';
  if(job.state==='failed'&&phase!=='ready')label+=job.orientation_search?.stop_reason==='timeout'?' · Истёк лимит времени':' · Ошибка';
  $('planning-progress-label').textContent=label;
  if(total>0){bar.max=total;bar.value=completed;}
  else if(job.state==='running'){bar.removeAttribute('value');}
  else{bar.max=1;bar.value=0;}
}
function renderJob(){
  const job=state?.job,active=isRunning();
  renderPlanningProgress(job);
  const chosen=job?.chosen_orientation;
  $('orientation-result').hidden=!chosen;
  if(chosen){
    const tilt=chosen.orientation_profile==='front_continuous'? `Единый контур · постоянный наклон ${chosen.tilt_deg}°`:
      chosen.orientation_profile==='sweep'? `Переменный наклон до ${chosen.tilt_deg}°`:
      chosen.orientation_profile==='radial'? `Наклон к центру кольца ${chosen.tilt_deg}°`:
      ['orbit','pipe_plate'].includes(chosen.orientation_profile)? `Поворот по окружности · наклон ${chosen.tilt_deg}°`:
      chosen.orientation_profile==='aimed'? `Наклон к шву до ${chosen.tilt_deg}°`:
      `Наклон ${chosen.tilt_deg}° · направление ${chosen.direction_deg}°`;
    const order=chosen.path_order?.endsWith('reverse')?' · обратный проход':
      chosen.path_order?.startsWith('loop_quarter_')?' · другая точка входа':'';
    const lift=chosen.front_lift_mm ? ` · подъём обхода косынки +${chosen.front_lift_mm} мм по Z` : '';
    const offset=Number.isFinite(chosen.offset_m)
      ? ` · отступ ${(chosen.offset_m*1000).toLocaleString('ru-RU',{maximumFractionDigits:2})} мм` : '';
    $('orientation-result').textContent=`${tilt} · доп. поворот ${chosen.roll_delta_deg}°${order}${lift}${offset}`;
  }
  $('operation-type').textContent=job?{preview:'ПРЕДПРОСМОТР',plan:'ПЛАНИРОВАНИЕ',execute:'ВЫПОЛНЕНИЕ'}[job.mode]:'ОЖИДАНИЕ';
  $('operation-phase').textContent=job?job.phase:'Всё начинается с выбора участка';
  $('operation-light').classList.toggle('active',active);$('activity-track').classList.toggle('running',active);$('activity-track').classList.toggle('done',job?.state==='succeeded');
  $('activity-track').hidden=Boolean(job?.planning_progress)&&
    (job.mode==='plan'||job.planning_progress.phase!=='ready'||!active);
  $('operation-subtitle').textContent=job?.stopping?'Запрошена отмена':active?'Процесс выполняется':job?.state==='failed'?'Смотрите причину в журнале':job?.state==='cancelled'?'Операция отменена':job?'Операция завершена':'Процесс не запущен';
  $('report-link').hidden=!job?.report;if(job?.report){$('report-link').href='/api/report/'+job.id;$('report-link').download='welding-'+job.id+'.json';}
  $('step-select').classList.toggle('active',!active||job?.mode==='preview');$('step-plan').classList.toggle('active',active&&job?.mode==='plan');$('step-execute').classList.toggle('active',active&&job?.mode==='execute');
  const list=$('history-list');list.replaceChildren();
  for(const item of state?.history||[]){const row=document.createElement('div');row.className='history-row';const text=document.createElement('div');text.textContent={preview:'Предпросмотр',plan:'План',execute:'Выполнение'}[item.mode];const detail=document.createElement('small');detail.textContent=`${new Date(item.started*1000).toLocaleTimeString('ru-RU')} · ${item.phase}`;text.append(detail);row.append(text);if(item.report){const a=document.createElement('a');a.href='/api/report/'+item.id;a.download='welding-'+item.id+'.json';a.textContent='↓ JSON';row.append(a);}list.append(row);}
}
function addLogs(entries){
  if(!entries.length)return;const log=$('logs');log.querySelector('.log-empty')?.remove();
  for(const entry of entries){const row=document.createElement('div');row.className='log-row'+(/ERROR|failed|Ошибка|Traceback/i.test(entry.text)?' error':/WARN/i.test(entry.text)?' warning':'');
    for(const [cls,text]of [['log-time',entry.time],['log-source',entry.source],['log-text',entry.text]]){const cell=document.createElement('span');cell.className=cls;cell.textContent=text;row.append(cell);}log.append(row);logLines++;}
  while(log.children.length>700)log.firstChild.remove();$('log-count').textContent=logLines;if($('follow-log').checked)log.scrollTop=log.scrollHeight;
}
async function poll(){
  if(polling)return;polling=true;
  try{const data=await api('/api/state?since='+lastSequence);const oldJob=state?.job;state=data;token=data.token;serverConnected=true;
    updateScannerView();
    const available=Boolean(data.health.robot?.available);
    if(available!==robotAvailable){sceneFraming=null;robotAvailable=available;}
    const robotSignature=JSON.stringify(data.health.robot||null);
    if(robotSignature!==lastRobotSignature){lastRobotSignature=robotSignature;if(geometry)draw();}
    addLogs(data.logs);lastSequence=data.sequence;
    const sig=JSON.stringify([data.scene.generation,data.health.moveit,data.health.objects]);
    if(sig!==objectSignature||!geometry){objectSignature=sig;const previous=$('object').value;const objects=data.health.objects;
      if(objects.length){$('object').replaceChildren(...objects.map(o=>{const option=document.createElement('option');option.value=o.id;option.textContent=`${o.id} · ${{box:'Параллелепипед',cylinder:'Цилиндр',mesh:'Mesh'}[o.shape]||'BOX'}${o.dimensions.length?' · '+o.dimensions.map(v=>Math.round(v*1000)).join(' × ')+' мм':''}`;return option;}));if(objects.some(o=>o.id===previous))$('object').value=previous;}
      $('object-id').textContent=$('object').value;refreshGeometry();}
    if(oldJob?.state==='running'&&data.job?.id===oldJob.id&&data.job.state!=='running')notify(data.job.state==='failed'?(data.job.error||'Операция завершилась с ошибкой'):'Операция завершена',data.job.state==='failed');
    renderJob();updateControls();
  }catch{serverConnected=false;updateScannerView();if(geometry)draw();updateControls();}finally{polling=false;}
}
async function start(mode){
  if(!validSettings()){notify('Проверьте значения параметров и начало / конец участка',true);return;}
  busy=true;updateControls();
  try{await api('/api/start',{mode,settings:readSettings()});await poll();}catch(error){notify(error.message,true);}finally{busy=false;updateControls();}
}
async function sceneAction(action){busy=true;updateControls();try{await api('/api/scene',{action,rviz:$('rviz').checked});await poll();}catch(error){notify(error.message,true);}finally{busy=false;updateControls();}}

async function applyWorkpiece(){
  if($('workpiece-shape').value==='cad')return;
  if(busy||isLocked())return;
  const shape=$('workpiece-shape').value,object=$('object').value;
  busy=true;updateControls();
  $('workpiece-hint').textContent='Обновляем заготовку в сцене MoveIt/RViz…';
  try{
    pendingWorkpiece=await api('/api/workpiece',{object,shape});
    ++geometryVersion;objectSignature=null;clearGeometry();
    await poll();
    notify('Заготовка заменена в RViz. Выберите грань или ребро.');
  }catch(error){notify(error.message,true);}
  finally{
    busy=false;
    $('workpiece-hint').textContent='Выбор детали заменяет её модель в MoveIt/RViz.';
    updateControls();
  }
}
$('workpiece-shape').addEventListener('change',applyWorkpiece);
$('workpiece-apply').onclick=applyWorkpiece;

for(const a of ['minus','plus'])for(const b of ['minus','plus'])for(const pair of [['x','y'],['x','z'],['y','z']]){const id=`${pair[0]}_${a}__${pair[1]}_${b}`,option=document.createElement('option');option.value=id;option.textContent=`Ребро ${axisName(pair[0]+'_'+a)} / ${axisName(pair[1]+'_'+b)}`;$('edge').append(option);}
$('settings-form').addEventListener('submit',e=>e.preventDefault());
for(const id of ['speed','offset','clearance','step','scaling','roll','face','edge','object','orientation-mode','tilt','tilt-direction','max-tilt','orientation-timeout'])$(id).addEventListener('input',changed);
for(const key of ['begin','end']){for(const suffix of ['','-number'])$(key+suffix).addEventListener('input',()=>{$(key+(suffix?'':'-number')).value=$(key+suffix).value;changed();});}
$('mode-face').onclick=()=>{selection='face';changed();};$('mode-edge').onclick=()=>{selection='edge';changed();};
$('seam-filter').onchange=()=>{renderSeams();draw();};
$('focus-workpiece').onclick=()=>{focusWorkpiece=true;$('show-robot').checked=false;sceneFraming=null;zoom=1;draw();};
$('full-range').onclick=()=>{for(const id of ['begin','begin-number'])$(id).value=0;for(const id of ['end','end-number'])$(id).value=100;changed();};
$('reset').onclick=()=>applySettings(defaults);
$('preview').onclick=()=>start('preview');$('plan').onclick=()=>start('plan');$('execute').onclick=()=>start('execute');
$('stop').onclick=async()=>{busy=true;updateControls();try{await api('/api/stop',{});await poll();}catch(error){notify(error.message,true);}finally{busy=false;updateControls();}};
$('scene-start').onclick=()=>sceneAction('start');$('scene-stop').onclick=()=>sceneAction('stop');
$('history-toggle').onclick=()=>{$('history-panel').hidden=!$('history-panel').hidden;};
$('clear-log').onclick=()=>{$('logs').replaceChildren();logLines=0;$('log-count').textContent='0';};
$('export-settings').onclick=()=>{const blob=new Blob([JSON.stringify(readSettings(),null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='welding-settings.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.querySelectorAll('[data-view]').forEach(button=>button.onclick=()=>{document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('selected',b===button));yaw=button.dataset.view==='top'?0:.75;pitch=button.dataset.view==='top'?Math.PI/2:.48;zoom=1;draw();});
$('fit-view').onclick=()=>{yaw=.75;pitch=.48;zoom=1;sceneFraming=null;draw();};
$('show-robot').addEventListener('change',()=>{if($('show-robot').checked)focusWorkpiece=false;zoom=1;sceneFraming=null;draw();});
$('scene-svg').addEventListener('pointerdown',event=>{dragging={x:event.clientX,y:event.clientY,yaw,pitch};dragMoved=false;});
window.addEventListener('pointermove',event=>{if(!dragging)return;const dx=event.clientX-dragging.x,dy=event.clientY-dragging.y;if(Math.abs(dx)+Math.abs(dy)<5&&!dragMoved)return;dragMoved=true;$('scene-svg').classList.add('dragging');yaw=dragging.yaw+dx*.009;pitch=Math.min(1.55,Math.max(-.7,dragging.pitch+dy*.008));draw();});
window.addEventListener('pointerup',()=>{dragging=null;$('scene-svg').classList.remove('dragging');setTimeout(()=>dragMoved=false,0);});
$('scene-svg').addEventListener('wheel',event=>{event.preventDefault();zoom=Math.max(.45,Math.min(1.7,zoom*(event.deltaY>0?.92:1.08)));draw();},{passive:false});
setInterval(()=>{const job=state?.job;const seconds=job?Math.max(0,Math.floor(((job.finished||Date.now()/1000)-job.started))):0;$('elapsed').textContent=`${String(Math.floor(seconds/60)).padStart(2,'0')}:${String(seconds%60).padStart(2,'0')}`;},1000);
let saved={};try{saved=JSON.parse(localStorage.getItem('weld-studio-settings')||'{}');}catch{}
if(saved?.version!==2&&saved?.orientation_timeout===120)saved.orientation_timeout=null;
applySettings(saved);poll();setInterval(poll,250);
