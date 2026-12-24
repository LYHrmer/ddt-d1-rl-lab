// node d1_mac/test_nav_density.mjs
// Check the encounter generator independently of the control policy.
import assert from 'node:assert/strict';
import {generatePeople} from './nav_people.js';

for(const [mode,count] of [['rush',5],['dense',8],['peak',12]]){
  let nearest=Infinity,peak=0,personSeconds=0,sumPeak=0;
  const runs=1000;
  for(let i=0;i<runs;i++){
    const {people,boxes}=generatePeople(mode,(3451*i+1)%1000000,false);
    assert.equal(people.length,count);
    const crossed=new Set();
    let n=0;
    for(let tick=1;tick<=6500;tick++){
      for(const p of people)p.advance(tick,[0,0],[0,0]);
      if(tick%20)continue;
      let simultaneous=0;
      for(let j=0;j<count;j++){
        const {x,y}=people[j];
        if(Math.abs(y)<.05&&x>1.5&&x<3.85)crossed.add(j);
        if(Math.abs(y)<=1&&x>=0&&x<=4.8)simultaneous++;
        assert.ok(Math.abs(y)<2.98);
        for(const b of boxes){
          const dx=Math.max(0,Math.abs(x-b.x)-b.hx),dy=Math.max(0,Math.abs(y-b.y)-b.hy);
          assert.ok(dx*dx+dy*dy>.22**2,'pillar overlap');
        }
        for(let k=0;k<j;k++){
          const q=people[k];
          nearest=Math.min(nearest,(x-q.x)**2+(y-q.y)**2);
        }
      }
      n=Math.max(n,simultaneous);
      personSeconds+=simultaneous*.04;
    }
    assert.equal(crossed.size,count,'everyone must cross the route');
    peak=Math.max(peak,n);
    sumPeak+=n;
  }
  assert.ok(nearest>.44**2,'pedestrian overlap');
  console.log({mode,runs,peak,meanPeak:sumPeak/runs,meanPersonSeconds:personSeconds/runs,
    nearest:Math.sqrt(nearest)});
}
