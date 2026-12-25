import * as THREE from 'three';

function texture(width, height, paint) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  paint(canvas.getContext('2d'), width, height);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

function randomGenerator(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

export function grassMaterial() {
  const random = randomGenerator(33);
  const map = texture(2048, 1024, (ctx, w, h) => {
    for (let i = 0; i < 14; i++) {
      ctx.fillStyle = i % 2 ? '#366732' : '#28582c';
      ctx.fillRect(Math.floor(i * w / 14), 0, Math.ceil(w / 14) + 1, h);
    }
    for (let i = 0; i < 82000; i++) {
      ctx.fillStyle = i % 2 ? 'rgba(224,217,155,.069)' : 'rgba(3,20,5,.087)';
      ctx.fillRect(random() * w, random() * h, 1 + random() * 4, 1 + random());
    }
  });
  map.anisotropy = 8;
  return new THREE.MeshStandardMaterial({ map, roughness: .96 });
}

export function addNet(goal, direction) {
  const points = [];
  const edge = (x1,y1,z1,x2,y2,z2) => points.push(new THREE.Vector3(x1,y1,z1), new THREE.Vector3(x2,y2,z2));
  const d = 2.08 * direction;
  for (let i=0;i<=28;i++) {
    const z=-3.66+i*7.32/28;
    edge(0,2.44,z,d,2.44,z);
    edge(d,2.44,z,d,.02,z);
  }
  for (let i=0;i<=10;i++) {
    const y=.02+i*2.42/10;
    edge(d,y,-3.66,d,y,3.66);
    for (const z of [-3.66,3.66]) edge(d,y,z,0,y,z);
  }
  for (let i=0;i<=9;i++) {
    const x=d*i/9;
    edge(x,2.44,-3.66,x,2.44,3.66);
    for (const z of [-3.66,3.66]) edge(x,2.44,z,x,.02,z);
  }
  goal.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({color:0xe9ddd0,transparent:true,opacity:.48,depthWrite:false})));
}

export function footballMaterial() {
  const map = texture(1024, 512, (ctx,w,h) => {
    ctx.fillStyle='#ece9df';
    ctx.fillRect(0,0,w,h);
    const pentagon = (u,v,rx,ry) => {
      ctx.beginPath();
      for(let j=0;j<5;j++) {
        const a=Math.PI*2*j/5-Math.PI/2;
        const x=u+Math.cos(a)*rx,y=v+Math.sin(a)*ry;
        if(j)ctx.lineTo(x,y);else ctx.moveTo(x,y);
      }
      ctx.closePath();
      ctx.fillStyle='#202838';
      ctx.fill();
      ctx.strokeStyle='#485663';
      ctx.lineWidth=2;
      ctx.stroke();
    };
    for(let r=0;r<4;r++) for(let c=-1;c<7;c++) {
      const x=(c+(r%2)*.5)*w/6;
      const y=(r+.5)*h/4;
      pentagon(x,y,r===0||r===3?61:43,39);
      ctx.beginPath();ctx.moveTo(x+44,y);ctx.lineTo(x+94,y+42);ctx.lineTo(x+137,y+18);
      ctx.strokeStyle='#93948a';ctx.lineWidth=2;ctx.stroke();
    }
  });
  return new THREE.MeshStandardMaterial({ map, roughness: .52, color: 0xffffff });
}

export function shadowMaterial() {
  const map=texture(64,64,(ctx,w,h)=>{
    const gradient=ctx.createRadialGradient(w/2,h/2,0,w/2,h/2,w/2);
    gradient.addColorStop(0,'rgba(0,0,0,.75)');
    gradient.addColorStop(1,'rgba(0,0,0,0)');
    ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);
  });
  return new THREE.MeshBasicMaterial({ map, transparent:true, depthWrite:false });
}

export function addStadium(scene, cinematic) {
  const sky = new THREE.Mesh(new THREE.SphereGeometry(225,32,16),new THREE.ShaderMaterial({
    side:THREE.BackSide, depthWrite:false,
    vertexShader:`varying vec3 skyDirection; void main(){skyDirection=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec3 skyDirection;
      void main(){vec3 d=normalize(skyDirection); float h=smoothstep(-.03,.62,d.y);
      vec3 col=mix(vec3(.82,.42,.29),vec3(.075,.13,.29),h);
      col+=vec3(.49,.26,.13)*pow(max(0.,dot(d,normalize(vec3(-.70,.14,.68)))),14.);
      gl_FragColor=vec4(col,1.);
      #include <colorspace_fragment>
      }`,
  }));
  sky.renderOrder=-10;
  scene.add(sky);
  const box = new THREE.BoxGeometry(1,1,1);
  const concrete = new THREE.MeshStandardMaterial({color:0x465064,roughness:.9});
  const rail = new THREE.MeshStandardMaterial({color:0xb2bec9,metalness:.36,roughness:.62});
  const fascia = new THREE.MeshStandardMaterial({color:0x14263d,roughness:.75});
  const lamp = new THREE.MeshBasicMaterial({color:0xffecbf,toneMapped:false});
  const stand = (parent, material, x,y,z,w,h,d) => {
    const obj=new THREE.Mesh(box,material);obj.position.set(x,y,z);obj.scale.set(w,h,d);parent.add(obj);return obj;
  };
  const apron = new THREE.Mesh(new THREE.PlaneGeometry(170,132),new THREE.MeshStandardMaterial({color:0x303748,roughness:.93}));
  apron.rotation.x=-Math.PI/2; apron.position.y=-.19; apron.receiveShadow=true; scene.add(apron);
  const surroundings = new THREE.Mesh(new THREE.CircleGeometry(215,48),
    new THREE.MeshStandardMaterial({color:0x313a38,roughness:1}));
  surroundings.rotation.x=-Math.PI/2;
  surroundings.position.y=-.23;
  scene.add(surroundings);
  const random = randomGenerator(835);
  const palette=[0xced4d9,0xdc6752,0x5d95ac,0x365267,0x99956e,0x754452,0xc3a443,0x264c4f];
  const object=new THREE.Object3D(), color=new THREE.Color();
  for (const [x,z,rotation,width] of [[0,-40,0,115],[0,40,Math.PI,115],[-58,0,Math.PI/2,75],[58,0,-Math.PI/2,75]]) {
    const section=new THREE.Group(); section.position.set(x,0,z); section.rotation.y=rotation; scene.add(section);
    const rows=13, columns=Math.floor(width/1.05);
    const people = new THREE.InstancedMesh(new THREE.BoxGeometry(.50,.74,.36),new THREE.MeshStandardMaterial({roughness:1}),rows*columns);
    const heads = new THREE.InstancedMesh(new THREE.SphereGeometry(.16,7,5),
      new THREE.MeshStandardMaterial({color:0xc9a38d,roughness:.92}),rows*columns);
    section.add(people,heads);
    let index=0;
    for (let row=0;row<rows;row++) {
      const y=.52+row*.53, depth=-2-row*.88;
      stand(section,concrete,0,y-.26,depth,width,.52,.89);
      for(let col=0;col<columns;col++) {
        if(col%21===0 || random()<.12)continue;
        object.position.set((col+.5)*width/columns-width/2,y+.36,depth+(random()-.5)*.17);
        object.rotation.y=(random()-.5)*.34;
        object.scale.set(.82+random()*.22,.68+random()*.42,1);
        object.updateMatrix();people.setMatrixAt(index,object.matrix);
        object.position.y += .35 * object.scale.y + .08;
        object.scale.setScalar(.76 + random()*.28);
        object.updateMatrix();
        heads.setMatrixAt(index,object.matrix);
        people.setColorAt(index++,color.setHex(palette[Math.floor(random()*palette.length)]));
      }
    }
    people.count=index;
    heads.count=index;
    stand(section,fascia,0,.66,-.75,width,1.32,.37);
    stand(section,rail,0,1.38,-.75,width,.10,.11);
    stand(section,fascia,0,8.05,-13,width,2.1,.65);
    const roof=stand(section,fascia,0,9.1,-9,width+1,.34,9);
    roof.rotation.x=.09;
    for(let i=-1;i<=1;i++) stand(section,rail,i*width*.36,4.3,-13,.25,8.4,.27);
  }
  const glow = cinematic ? texture(64,64,(ctx,w,h)=>{
    const g=ctx.createRadialGradient(w/2,h/2,0,w/2,h/2,w/2);
    g.addColorStop(0,'rgba(255,231,176,.8)');g.addColorStop(1,'rgba(255,231,176,0)');
    ctx.fillStyle=g;ctx.fillRect(0,0,w,h);
  }) : null;
  for(const x of [-59,59]) for(const z of [-43,43]) {
    stand(scene,rail,x,11,z,.48,22,.48);
    stand(scene,fascia,x,21.8,z,4.3,1.65,.55);
    for (let i=-2;i<=2;i++) for(let r=0;r<2;r++) {
      stand(scene,lamp,x+i*.76,21.45+r*.62,z-Math.sign(z)*.32,.47,.35,.12);
    }
    if (glow) {
      const halo=new THREE.Sprite(new THREE.SpriteMaterial({map:glow,transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,toneMapped:false,opacity:.48}));
      halo.position.set(x,21.75,z-Math.sign(z)*.72);halo.scale.set(8,6,1);scene.add(halo);
    }
  }
}
