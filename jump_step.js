// Same distance-conditioned step primitive as jump_step.py.
// Each knot is [thigh rad, calf rad, wheel rad/s]. Keep the vector speed loop.
const axles=[
  [0.177841,[
    [0.063394, -0.027843, -0.099715],
    [-0.013177, 0.386592, 1.92454],
    [0.235099, -0.314799, 3.554616],
    [0.1042, -0.391148, 1.970346],
    [-0.242812, -0.361698, 1.917748],
    [-0.230304, -0.109325, 3.412676],
    [-0.023104, -0.04847, 1.271337],
  ]],
  [-0.188293,[
    [0.20395, 0.127188, -0.996784],
    [-0.165906, 0.17692, -0.539859],
    [0.134412, -0.371904, 2.488244],
    [0.129173, -0.370638, 2.560168],
    [-0.096825, -0.345339, 4.977855],
    [-0.106242, -0.252416, 0.545799],
    [-0.058946, -0.240894, -0.037182],
  ]],
];
export function stepDelta(dx,speed){
  const out=[0,0,0,0,0,0];
  if(speed<=0||!Number.isFinite(speed)||!Number.isFinite(dx))return out;
  for(const [a,[offset,knots]] of axles.entries()){
    const phase=(offset-dx)/.04+5,k=Math.floor(phase),u=phase-k;
    if(k< -1||k>=knots.length)continue;
    for(let j=0;j<3;j++)out[3*a+j]=(1-u)*(knots[k]?.[j]??0)+u*(knots[k+1]?.[j]??0);
  }
  return out;
}
