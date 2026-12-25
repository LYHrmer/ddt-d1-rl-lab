// Preserve the same feature and previous-policy code in train and deployment.
import {readFileSync} from 'node:fs';
import {energyFeatures} from './nav_energy_features.js';
import {predictRouteCost} from './nav_cost.js';
for(const file of process.argv.slice(2)){
  for(const line of readFileSync(file,'utf8').trim().split('\n')){
    if(!line)continue;
    const r=JSON.parse(line),p=r.route;
    const plan={legs:p.legs.map(([distance,turn,floor,bends])=>({distance,turn,floor,bends,startYaw:r.yaw0})),
      edges:p.margins.map((margin,i)=>({margin,rail:{hz:p.heights[i]/2},action:p.option.split('+')[i],
        approach:r.legs[i],yaw:r.directions[i]})),tail:r.legs.at(-1)};
    r.features=energyFeatures(plan,r.dt,r.stops);
    r.previous=predictRouteCost(plan,r.dt);
    console.log(JSON.stringify(r));
  }
}
