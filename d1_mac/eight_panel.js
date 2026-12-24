 // Only completed control intervals are used for the live load bars.
 function loadView(c,ms){
   const tick=Math.floor(ms/(1000*dt)),loads=c.load[tick-1];
   text('轮组承重',24,507,21,ink,680);
   rect(168,499,15,15,teal,3);text('其他支撑',193,507,17,muted);
   rect(295,499,15,15,rust,3);text('过沿前台阶支撑',320,507,17,muted);
   text('20 ms 均值',696,507,17,muted,540,'right');
   for(const [i,name] of ['前轮','后轮'].entries()){
     const x=24+i*346;
     text(name,x,540,18,ink,620);
     rect(x+52,532,182,16,'#e4edf1',3);
     if(loads){
       const total=loads[i],edge=loads[i+2],size=182*clamp(total/1000,0,1);
       if(size>0){
         rect(x+52,532,size,16,teal);
         rect(x+52,532,size*edge/total,16,rust);
       }
     }
     text(loads?fixed(loads[i],0)+' N':'—',x+326,540,18,ink,660,'right');
   }
   line(24,561,696,561,'#d9e4e8');
   text('过沿前向上冲量  N·s',24,583,19,ink,650);
   text('整段统计　绿色表示主动抬腿',696,583,17,muted,550,'right');
   for(const [i,s] of c.risers.entries()){
     const x=24+170*i,done=s.cross_ms!=null&&s.cross_ms<=ms;
     rect(x,602,162,77,done?'#e6f3f1':'#f1f5f7',7);
     if(done)rect(x,602,162,4,teal,2);
     text(stepName(i+1),x+11,623,17,ink,660);
     text(!s.crossed?'未越沿':s.active?'主动':'抬腿不足',x+151,623,16,s.active?teal:rust,620,'right');
     for(const [j,a] of ['front','rear'].entries()){
       const ok=s[a+'_edge_ms']!=null;
       const number=ok?fixed(s[a+'_upward_impulse_ns'],1):'—';
       text((j?'后 ':'前 ')+number,x+41+80*j,657,17,ok?s[a+'_active']?teal:rust:muted,620,'center');
     }
   }
 }
 $('panel').onchange=draw;
 $('failure').onclick=()=>seek((clips().before.rows.length-1)*dt-.4);
