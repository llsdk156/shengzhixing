/**
 * 「声之形」活动二影院级实时程序化 3D 战斗特效系统（V3）
 * - 支持任意手语词汇实时编译驱动：8 大 3D 几何引擎 × 8 种程序化 Canvas 粒子贴图 × 动态配色/速度/震屏/地面光反射
 *   1. projectile      : 炽核光球 + 旋转螺旋环 + 240 粒曳光拖尾 + 命中爆裂冲击波（火/太阳/热/陨石...）
 *   2. sky_strike      : 多分支天穹落雷/光矛直劈 + 高能爆闪 + 地面电环炸裂（雷/电/剑/快...）
 *   3. dome_aura       : 新中式六边形结界光盘 + 3D 线框穹顶 + 地面旋转符文环（保护/安全/家/盾...）
 *   4. vortex_storm    : 三重弯月风刃 + 螺旋龙卷粒子流横扫战场（风/云/飞/蓄能...）
 *   5. bloom_wave      : 地面莲纹光阵 + 螺旋升腾粒子泉柱 + 柔和光晕扩散（水/下雨/河/治愈/健康...）
 *   6. rising_pillars  : 五座多棱水晶/冰柱破土升起 + 雪花结晶爆发寒雾（冰/雪/冷/冬/山/石...）
 *   7. orbit_swarms    : 双轨公转星辰/花瓣/爱心群绕身聚能并齐射/环绕治愈（爱/花/春天/星星/月亮...）
 *   8. ground_shatter  : 地面多层脉冲震荡环沿战线递进爆裂 + 飞溅能量碎片（手机/信号/震波/大地...）
 */
import * as THREE from 'three';

function hexToThreeColor(hex, fallback = 0xff7a22) {
  try {
    if (typeof hex === 'number') return new THREE.Color(hex);
    if (typeof hex === 'string' && hex.trim()) return new THREE.Color(hex.trim());
  } catch (_) {}
  return new THREE.Color(fallback);
}

function createShapeTexture(shape = 'spark') {
  const sz = 128;
  const c = document.createElement('canvas');
  c.width = sz;
  c.height = sz;
  const ctx = c.getContext('2d');
  const cx = sz / 2;
  const cy = sz / 2;

  ctx.clearRect(0, 0, sz, sz);

  if (shape === 'snowflake') {
    const g = ctx.createRadialGradient(cx, cy, 2, cx, cy, sz * 0.45);
    g.addColorStop(0, 'rgba(255,255,255,0.95)');
    g.addColorStop(0.4, 'rgba(215,248,255,0.45)');
    g.addColorStop(1, 'rgba(180,240,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, sz, sz);
    ctx.strokeStyle = 'rgba(255,255,255,0.98)';
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      const ex = cx + Math.cos(a) * 44;
      const ey = cy + Math.sin(a) * 44;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      const bx = cx + Math.cos(a) * 26;
      const by = cy + Math.sin(a) * 26;
      for (const s of [-0.55, 0.55]) {
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(bx + Math.cos(a + s) * 14, by + Math.sin(a + s) * 14);
        ctx.stroke();
      }
    }
  } else if (shape === 'heart') {
    ctx.save();
    ctx.translate(cx, cy + 6);
    const g = ctx.createRadialGradient(0, -8, 4, 0, 0, 52);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.55, 'rgba(255,220,235,0.92)');
    g.addColorStop(1, 'rgba(255,160,195,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(0, 34);
    ctx.bezierCurveTo(-50, 6, -48, -36, -18, -36);
    ctx.bezierCurveTo(-4, -36, 0, -22, 0, -16);
    ctx.bezierCurveTo(0, -22, 4, -36, 18, -36);
    ctx.bezierCurveTo(48, -36, 50, 6, 0, 34);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  } else if (shape === 'petal') {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-Math.PI / 6);
    const g = ctx.createRadialGradient(0, -10, 4, 0, 0, 46);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.65, 'rgba(255,235,245,0.88)');
    g.addColorStop(1, 'rgba(255,200,225,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(0, -44);
    ctx.quadraticCurveTo(32, -8, 0, 42);
    ctx.quadraticCurveTo(-32, -8, 0, -44);
    ctx.fill();
    ctx.restore();
  } else if (shape === 'star') {
    const g = ctx.createRadialGradient(cx, cy, 2, cx, cy, 52);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.35, 'rgba(255,250,220,0.85)');
    g.addColorStop(1, 'rgba(255,230,150,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const r = i % 2 === 0 ? 50 : 14;
      const a = (i * Math.PI) / 4;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
  } else if (shape === 'droplet') {
    const g = ctx.createRadialGradient(cx, cy + 6, 4, cx, cy, 46);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.55, 'rgba(210,255,245,0.88)');
    g.addColorStop(1, 'rgba(130,245,220,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(cx, cy - 44);
    ctx.bezierCurveTo(cx + 34, cy - 2, cx + 32, cy + 40, cx, cy + 42);
    ctx.bezierCurveTo(cx - 32, cy + 40, cx - 34, cy - 2, cx, cy - 44);
    ctx.fill();
  } else if (shape === 'ring') {
    ctx.strokeStyle = 'rgba(255,255,255,0.96)';
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, 38, 0, Math.PI * 2);
    ctx.stroke();
    const g = ctx.createRadialGradient(cx, cy, 18, cx, cy, 56);
    g.addColorStop(0, 'rgba(255,255,255,0.1)');
    g.addColorStop(0.7, 'rgba(255,255,255,0.55)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, sz, sz);
  } else if (shape === 'bolt') {
    ctx.fillStyle = 'rgba(255,255,255,0.98)';
    ctx.shadowColor = 'rgba(180,235,255,0.95)';
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.moveTo(cx + 12, cy - 48);
    ctx.lineTo(cx - 18, cy + 2);
    ctx.lineTo(cx + 2, cy + 2);
    ctx.lineTo(cx - 14, cy + 48);
    ctx.lineTo(cx + 22, cy - 6);
    ctx.lineTo(cx + 2, cy - 6);
    ctx.closePath();
    ctx.fill();
  } else {
    // spark / flame default soft radial glow
    const g = ctx.createRadialGradient(cx, cy, 2, cx, cy, sz / 2);
    g.addColorStop(0.0, 'rgba(255,255,255,1)');
    g.addColorStop(0.32, 'rgba(255,245,220,0.85)');
    g.addColorStop(0.72, 'rgba(255,220,175,0.22)');
    g.addColorStop(1.0, 'rgba(255,200,150,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, sz, sz);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function createJadeBaguaShieldTexture() {
  const sz = 512;
  const c = document.createElement('canvas');
  c.width = sz;
  c.height = sz;
  const ctx = c.getContext('2d');
  const cx = sz / 2;
  const cy = sz / 2;

  const bg = ctx.createRadialGradient(cx, cy, 18, cx, cy, sz * 0.48);
  bg.addColorStop(0.0, 'rgba(255, 255, 255, 0.14)');
  bg.addColorStop(0.68, 'rgba(255, 255, 255, 0.28)');
  bg.addColorStop(0.90, 'rgba(255, 255, 255, 0.92)');
  bg.addColorStop(1.0, 'rgba(255, 255, 255, 0)');
  ctx.fillStyle = bg;
  ctx.beginPath();
  ctx.arc(cx, cy, sz * 0.48, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.arc(cx, cy, sz * 0.44, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.78)';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.arc(cx, cy, sz * 0.34, 0, Math.PI * 2);
  ctx.stroke();

  for (const rot of [0, Math.PI / 6]) {
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = rot + (i * Math.PI) / 3;
      const x = cx + Math.cos(a) * sz * 0.41;
      const y = cy + Math.sin(a) * sz * 0.41;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
  }

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.90)';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(cx, cy, sz * 0.12, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

export class BattleVfxManager {
  constructor(parentGroup) {
    this.root = new THREE.Group();
    parentGroup.add(this.root);
    this.textures = {
      spark: createShapeTexture('spark'),
      snowflake: createShapeTexture('snowflake'),
      petal: createShapeTexture('petal'),
      bolt: createShapeTexture('bolt'),
      ring: createShapeTexture('ring'),
      droplet: createShapeTexture('droplet'),
      star: createShapeTexture('star'),
      heart: createShapeTexture('heart'),
    };
    this.shieldTex = createJadeBaguaShieldTexture();
    this.effects = [];

    this.impactLight = new THREE.PointLight(0xff7a22, 0, 9.5, 1.35);
    this.impactLight.position.set(0, 1.2, 0.35);
    this.root.add(this.impactLight);
  }

  _getTex(shape) {
    return this.textures[shape] || this.textures.spark;
  }

  spawn(vfxType, fromPos, toPos, onImpact, recipe = null) {
    if (recipe && typeof recipe === 'object' && recipe.archetype) {
      this.spawnProcedural(recipe, fromPos, toPos, onImpact);
      return;
    }
    const kind = (vfxType || 'fire').toLowerCase();
    if (kind.includes('shield') || kind.includes('guard')) {
      this.spawnProcedural({
        archetype: 'dome_aura',
        particle_shape: 'ring',
        primary_color: '#26D8BC',
        secondary_color: '#CCFBF1',
        glow_color: '#14B8A6',
        particle_count: 160,
        speed: 0.9,
        scale: 1.12,
        duration: 1.65,
        target_mode: 'self',
      }, fromPos, toPos, onImpact);
    } else if (kind.includes('ice')) {
      this.spawnProcedural({
        archetype: 'rising_pillars',
        particle_shape: 'snowflake',
        primary_color: '#7CE8FF',
        secondary_color: '#E6FAFF',
        glow_color: '#2AB8F5',
        particle_count: 200,
        speed: 1.05,
        scale: 1.12,
        duration: 1.45,
        target_mode: 'enemy',
      }, fromPos, toPos, onImpact);
    } else if (kind.includes('heal') || kind.includes('water')) {
      this.spawnProcedural({
        archetype: 'bloom_wave',
        particle_shape: 'droplet',
        primary_color: '#2CE8B5',
        secondary_color: '#A7F3D0',
        glow_color: '#10B981',
        particle_count: 180,
        speed: 0.95,
        scale: 1.14,
        duration: 1.5,
        target_mode: 'self',
      }, fromPos, toPos, onImpact);
    } else if (kind.includes('wind') || kind.includes('charge')) {
      this.spawnProcedural({
        archetype: 'vortex_storm',
        particle_shape: 'ring',
        primary_color: '#5EEAD4',
        secondary_color: '#FEF08A',
        glow_color: '#34D399',
        particle_count: 210,
        speed: 1.3,
        scale: 1.1,
        duration: 1.2,
        target_mode: 'enemy',
      }, fromPos, toPos, onImpact);
    } else if (kind.includes('light') || kind.includes('thunder')) {
      this.spawnProcedural({
        archetype: 'sky_strike',
        particle_shape: 'bolt',
        primary_color: '#A78BFA',
        secondary_color: '#E0F2FE',
        glow_color: '#60A5FA',
        particle_count: 200,
        speed: 1.4,
        scale: 1.2,
        duration: 1.0,
        target_mode: 'enemy',
      }, fromPos, toPos, onImpact);
    } else {
      this.spawnProcedural({
        archetype: 'projectile',
        particle_shape: 'spark',
        primary_color: '#FF6A1A',
        secondary_color: '#FFD166',
        glow_color: '#FF4500',
        particle_count: 230,
        speed: 1.15,
        scale: 1.12,
        duration: 1.28,
        target_mode: 'enemy',
      }, fromPos, toPos, onImpact);
    }
  }

  spawnProcedural(recipe, fromPos, toPos, onImpact) {
    const r = {
      archetype: recipe.archetype || 'projectile',
      particle_shape: recipe.particle_shape || 'spark',
      c1: hexToThreeColor(recipe.primary_color, 0xff6a1a),
      c2: hexToThreeColor(recipe.secondary_color, 0xffd166),
      glow: hexToThreeColor(recipe.glow_color, 0xff4500),
      count: Math.max(80, Math.min(320, Number(recipe.particle_count || 200))),
      speed: Math.max(0.6, Math.min(2.0, Number(recipe.speed || 1.1))),
      scale: Math.max(0.8, Math.min(1.6, Number(recipe.scale || 1.12))),
      duration: Math.max(0.85, Math.min(2.2, Number(recipe.duration || 1.35))),
      target_mode: recipe.target_mode || 'enemy',
    };
    const tex = this._getTex(r.particle_shape);
    const anchorPos = r.target_mode === 'self' ? fromPos : toPos;

    switch (r.archetype) {
      case 'dome_aura':
        this._spawnDomeAura(fromPos, toPos, r, tex);
        if (onImpact) setTimeout(onImpact, 220);
        break;
      case 'sky_strike':
        this._spawnSkyStrike(anchorPos, r, tex, onImpact);
        break;
      case 'bloom_wave':
        this._spawnBloomWave(anchorPos, r, tex);
        if (onImpact) setTimeout(onImpact, 240);
        break;
      case 'vortex_storm':
        this._spawnVortexStorm(fromPos, toPos, r, tex, onImpact);
        break;
      case 'rising_pillars':
        this._spawnRisingPillars(anchorPos, r, tex, onImpact);
        break;
      case 'orbit_swarms':
        this._spawnOrbitSwarms(fromPos, toPos, r, tex, onImpact);
        break;
      case 'ground_shatter':
        this._spawnGroundShatter(fromPos, toPos, r, tex, onImpact);
        break;
      case 'projectile':
      default:
        this._spawnProjectile(fromPos, toPos, r, tex, onImpact);
        break;
    }
  }

  // 1. 炽核飞射弹道（火/太阳/熔岩/任意强攻词）
  _spawnProjectile(fromPos, toPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const start = fromPos.clone().add(new THREE.Vector3(0, 1.18, 0.06));
    const end = toPos.clone().add(new THREE.Vector3(0, 1.12, 0.06));

    const coreGeo = new THREE.SphereGeometry(0.17 * r.scale, 20, 20);
    const coreMat = new THREE.MeshBasicMaterial({ color: r.c2, transparent: true, opacity: 0.96 });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    coreMesh.position.copy(start);
    group.add(coreMesh);

    const haloMat = new THREE.SpriteMaterial({
      map: tex,
      color: r.c1,
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    const halo = new THREE.Sprite(haloMat);
    halo.scale.set(1.2 * r.scale, 1.2 * r.scale, 1);
    halo.position.copy(start);
    group.add(halo);

    const vortexGeo = new THREE.TorusGeometry(0.28 * r.scale, 0.032, 10, 32);
    const vortexMat = new THREE.MeshBasicMaterial({
      color: r.c2,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const vortex = new THREE.Mesh(vortexGeo, vortexMat);
    vortex.position.copy(start);
    group.add(vortex);

    const count = r.count;
    const positions = new Float32Array(count * 3);
    const vels = [];
    for (let i = 0; i < count; i++) {
      positions[i * 3] = start.x;
      positions[i * 3 + 1] = start.y;
      positions[i * 3 + 2] = start.z;
      const theta = Math.random() * Math.PI * 2;
      const phi = (Math.random() - 0.35) * Math.PI;
      const spd = (1.3 + Math.random() * 2.8) * r.speed;
      vels.push(new THREE.Vector3(
        Math.cos(theta) * Math.cos(phi) * spd,
        Math.sin(phi) * spd + 0.7,
        Math.sin(theta) * Math.cos(phi) * spd * 0.7,
      ));
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.34 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    const shockGeo = new THREE.RingGeometry(0.12, 0.24, 36);
    const shockMat = new THREE.MeshBasicMaterial({
      color: r.c2,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const shockwave = new THREE.Mesh(shockGeo, shockMat);
    shockwave.position.copy(end);
    shockwave.rotation.y = Math.PI * 0.5;
    group.add(shockwave);

    this.root.add(group);
    const flightDur = 0.44 / r.speed;
    let impacted = false;

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const flightT = Math.min(1, age / flightDur);
        const cur = new THREE.Vector3().lerpVectors(start, end, flightT);
        cur.y += Math.sin(flightT * Math.PI) * 0.22;

        coreMesh.position.copy(cur);
        halo.position.copy(cur);
        vortex.position.copy(cur);
        vortex.rotation.x += dt * 12 * r.speed;
        vortex.rotation.y += dt * 15 * r.speed;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(cur.x, 1.05, 0.45);
        this.impactLight.intensity = 5.2 * Math.max(0, 1 - age / r.duration);

        if (flightT >= 1 && !impacted) {
          impacted = true;
          if (onImpact) onImpact();
        }

        const arr = pGeo.attributes.position.array;
        if (!impacted) {
          for (let i = count - 1; i > 2; i--) {
            arr[i * 3] = arr[(i - 3) * 3] + (Math.random() - 0.5) * 0.035;
            arr[i * 3 + 1] = arr[(i - 3) * 3 + 1] + 0.014 + (Math.random() - 0.5) * 0.025;
            arr[i * 3 + 2] = arr[(i - 3) * 3 + 2] + (Math.random() - 0.5) * 0.035;
          }
          for (let k = 0; k < 3; k++) {
            arr[k * 3] = cur.x + (Math.random() - 0.5) * 0.08;
            arr[k * 3 + 1] = cur.y + (Math.random() - 0.5) * 0.08;
            arr[k * 3 + 2] = cur.z + (Math.random() - 0.5) * 0.08;
          }
        } else {
          const post = age - flightDur;
          const fade = Math.max(0, 1 - post / Math.max(0.25, r.duration - flightDur));
          coreMesh.scale.setScalar(1 + post * 2.3);
          coreMat.opacity = Math.max(0, 1 - post / 0.25);
          halo.scale.setScalar(1.2 * r.scale + post * 2.4);
          haloMat.opacity = fade;
          vortexMat.opacity = Math.max(0, 0.85 - post * 2.2);
          shockwave.scale.setScalar(1 + post * 7.5);
          shockMat.opacity = Math.max(0, 0.95 - post * 1.9);
          pMat.opacity = fade;
          for (let i = 0; i < count; i++) {
            arr[i * 3] += vels[i].x * dt;
            arr[i * 3 + 1] += vels[i].y * dt;
            arr[i * 3 + 2] += vels[i].z * dt;
            vels[i].y -= 2.4 * dt;
          }
        }
        pGeo.attributes.position.needsUpdate = true;
      },
      dispose: () => {
        this.root.remove(group);
        [coreGeo, coreMat, haloMat, vortexGeo, vortexMat, pGeo, pMat, shockGeo, shockMat].forEach((x) => x.dispose());
      },
    });
  }

  // 2. 玄玉结界穹顶（保护/安全/家/盾）
  _spawnDomeAura(fromPos, toPos, r, tex) {
    const dirSign = toPos.x >= fromPos.x ? 1 : -1;
    const group = new THREE.Group();

    const discGeo = new THREE.PlaneGeometry(1.52 * r.scale, 1.52 * r.scale);
    const discMat = new THREE.MeshBasicMaterial({
      map: this.shieldTex,
      color: r.c1,
      transparent: true,
      opacity: 0.95,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const disc = new THREE.Mesh(discGeo, discMat);
    disc.position.set(fromPos.x + dirSign * 0.62, 1.05, 0.06);
    disc.rotation.y = dirSign * 1.06;
    group.add(disc);

    const domeGeo = new THREE.IcosahedronGeometry(0.84 * r.scale, 2);
    const domeMat = new THREE.MeshBasicMaterial({
      color: r.c2,
      wireframe: true,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const dome = new THREE.Mesh(domeGeo, domeMat);
    dome.position.set(fromPos.x, 1.02, 0.04);
    group.add(dome);

    const floorGeo = new THREE.RingGeometry(0.55, 0.74, 42);
    const floorMat = new THREE.MeshBasicMaterial({
      color: r.c1,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const floorRing = new THREE.Mesh(floorGeo, floorMat);
    floorRing.rotation.x = -Math.PI / 2;
    floorRing.position.set(fromPos.x, 0.03, 0);
    group.add(floorRing);

    // 环绕浮升护盾微粒
    const pCount = 70;
    const pPos = new Float32Array(pCount * 3);
    const pAng = [];
    for (let i = 0; i < pCount; i++) {
      const a = (i / pCount) * Math.PI * 2;
      pAng.push(a);
      pPos[i * 3] = fromPos.x + Math.cos(a) * 0.82;
      pPos[i * 3 + 1] = 0.2 + Math.random() * 1.5;
      pPos[i * 3 + 2] = Math.sin(a) * 0.82;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.22,
      map: tex,
      color: r.c2,
      transparent: true,
      opacity: 0.88,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    this.root.add(group);
    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const grow = Math.min(1, age / 0.24);
        const ease = 1 - Math.pow(1 - grow, 3);
        disc.scale.setScalar(0.18 + ease * 0.88);
        disc.rotation.z += dt * 1.15;
        dome.scale.setScalar(0.25 + ease * 0.85);
        dome.rotation.y += dt * 0.85;
        floorRing.rotation.z -= dt * 1.4;

        const arr = pGeo.attributes.position.array;
        for (let i = 0; i < pCount; i++) {
          const a = pAng[i] + age * 2.2;
          arr[i * 3] = fromPos.x + Math.cos(a) * 0.82;
          arr[i * 3 + 1] = (arr[i * 3 + 1] + dt * 0.55) % 1.85;
          arr[i * 3 + 2] = Math.sin(a) * 0.82;
        }
        pGeo.attributes.position.needsUpdate = true;

        const fade = age > r.duration * 0.65 ? Math.max(0, 1 - (age - r.duration * 0.65) / (r.duration * 0.35)) : 1;
        discMat.opacity = 0.95 * fade;
        domeMat.opacity = 0.36 * fade;
        floorMat.opacity = 0.82 * fade;
        pMat.opacity = 0.88 * fade;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(fromPos.x + dirSign * 0.4, 1.1, 0.45);
        this.impactLight.intensity = 3.6 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        [discGeo, discMat, domeGeo, domeMat, floorGeo, floorMat, pGeo, pMat].forEach((x) => x.dispose());
      },
    });
  }

  // 3. 苍穹天雷/光矛直劈（雷/电/剑/快）
  _spawnSkyStrike(toPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const lines = [];

    for (let b = 0; b < 4; b++) {
      const pts = [];
      const segs = 15;
      for (let i = 0; i <= segs; i++) {
        const frac = i / segs;
        const j = i === 0 || i === segs ? 0 : (b === 0 ? 0.22 : 0.46);
        pts.push(new THREE.Vector3(
          toPos.x + (Math.random() - 0.5) * j + (b - 1.5) * 0.12 * (1 - frac),
          4.1 * (1 - frac) + 0.10,
          toPos.z + (Math.random() - 0.5) * j * 0.4,
        ));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: b === 0 ? 0xffffff : (b % 2 === 1 ? r.c1 : r.c2),
        transparent: true,
        opacity: 1.0,
      });
      group.add(new THREE.Line(geo, mat));
      lines.push({ geo, mat });
    }

    const flashMat = new THREE.SpriteMaterial({
      map: tex,
      color: r.c2,
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    const flash = new THREE.Sprite(flashMat);
    flash.position.set(toPos.x, 1.15, 0.14);
    flash.scale.set(2.3 * r.scale, 2.3 * r.scale, 1);
    group.add(flash);

    // 爆溅电火花粒子
    const count = Math.min(180, r.count);
    const pos = new Float32Array(count * 3);
    const vels = [];
    for (let i = 0; i < count; i++) {
      pos[i * 3] = toPos.x;
      pos[i * 3 + 1] = 0.4 + Math.random() * 1.1;
      pos[i * 3 + 2] = toPos.z;
      const a = Math.random() * Math.PI * 2;
      const sp = 1.6 + Math.random() * 3.0;
      vels.push(new THREE.Vector3(Math.cos(a) * sp, 0.8 + Math.random() * 2.4, Math.sin(a) * sp * 0.6));
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.28 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    const ringGeo = new THREE.RingGeometry(0.18, 0.36, 36);
    const ringMat = new THREE.MeshBasicMaterial({
      color: r.c1,
      transparent: true,
      opacity: 0.95,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(toPos.x, 0.04, 0);
    group.add(ring);

    this.root.add(group);
    if (onImpact) setTimeout(onImpact, 110);

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const fade = Math.max(0, 1 - age / r.duration);
        lines.forEach((l) => { l.mat.opacity = fade * (0.45 + Math.random() * 0.55); });
        flashMat.opacity = fade;
        flash.scale.setScalar(2.3 * r.scale * (1 - age * 0.45));
        ring.scale.setScalar(1 + age * 4.8);
        ringMat.opacity = Math.max(0, 0.95 - age * 1.3);

        const arr = pGeo.attributes.position.array;
        for (let i = 0; i < count; i++) {
          arr[i * 3] += vels[i].x * dt;
          arr[i * 3 + 1] += vels[i].y * dt;
          arr[i * 3 + 2] += vels[i].z * dt;
          vels[i].y -= 3.8 * dt;
        }
        pGeo.attributes.position.needsUpdate = true;
        pMat.opacity = fade;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(toPos.x, 1.4, 0.5);
        this.impactLight.intensity = 6.8 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        lines.forEach((l) => { l.geo.dispose(); l.mat.dispose(); });
        [flashMat, pGeo, pMat, ringGeo, ringMat].forEach((x) => x.dispose());
      },
    });
  }

  // 4. 碧波甘露/灵泉绽放（水/下雨/河/治愈）
  _spawnBloomWave(anchorPos, r, tex) {
    const group = new THREE.Group();
    const count = Math.min(180, r.count);
    const positions = new Float32Array(count * 3);
    const angles = [];
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 8;
      angles.push(a);
      positions[i * 3] = anchorPos.x + Math.cos(a) * 0.58;
      positions[i * 3 + 1] = (i / count) * 1.85;
      positions[i * 3 + 2] = anchorPos.z + Math.sin(a) * 0.58;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.28 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(geo, mat));

    const rings = [];
    for (let k = 0; k < 2; k++) {
      const ringGeo = new THREE.RingGeometry(0.42 + k * 0.25, 0.56 + k * 0.25, 42);
      const ringMat = new THREE.MeshBasicMaterial({
        color: k === 0 ? r.c1 : r.c2,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(anchorPos.x, 0.03 + k * 0.02, 0);
      group.add(ring);
      rings.push({ ring, ringGeo, ringMat });
    }

    this.root.add(group);
    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const arr = geo.attributes.position.array;
        for (let i = 0; i < count; i++) {
          const a = angles[i] + age * 5.2 * r.speed;
          const rad = 0.62 - (arr[i * 3 + 1] / 2.2) * 0.24;
          arr[i * 3] = anchorPos.x + Math.cos(a) * rad;
          arr[i * 3 + 1] = (arr[i * 3 + 1] + dt * 1.28 * r.speed) % 2.05;
          arr[i * 3 + 2] = anchorPos.z + Math.sin(a) * rad;
        }
        geo.attributes.position.needsUpdate = true;
        const fade = age > r.duration * 0.62 ? Math.max(0, 1 - (age - r.duration * 0.62) / (r.duration * 0.38)) : 1;
        mat.opacity = 0.95 * fade;
        rings.forEach((rg, idx) => {
          rg.ring.scale.setScalar(1 + Math.sin(age * 4.5 + idx) * 0.16 + age * 0.25);
          rg.ringMat.opacity = 0.85 * fade;
        });

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(anchorPos.x, 1.15, 0.45);
        this.impactLight.intensity = 3.8 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        [geo, mat].forEach((x) => x.dispose());
        rings.forEach((rg) => { rg.ringGeo.dispose(); rg.ringMat.dispose(); });
      },
    });
  }

  // 5. 青岚疾风涡流斩（风/云/飞/蓄能）
  _spawnVortexStorm(fromPos, toPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const start = fromPos.clone().add(new THREE.Vector3(0, 1.12, 0.08));
    const end = toPos.clone().add(new THREE.Vector3(0, 1.12, 0.08));
    const blades = [];

    for (let i = 0; i < 4; i++) {
      const geo = new THREE.TorusGeometry((0.36 + i * 0.09) * r.scale, 0.032, 8, 28, Math.PI * 0.78);
      const mat = new THREE.MeshBasicMaterial({
        color: i % 2 === 1 ? r.c2 : r.c1,
        transparent: true,
        opacity: 0.92,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const m = new THREE.Mesh(geo, mat);
      m.position.copy(start);
      m.rotation.z = (i - 1.5) * 0.32;
      group.add(m);
      blades.push({ m, geo, mat, delay: i * 0.07 });
    }

    const pCount = Math.min(180, r.count);
    const pPos = new Float32Array(pCount * 3);
    const pOffsets = [];
    for (let i = 0; i < pCount; i++) {
      pOffsets.push({ a: Math.random() * Math.PI * 2, rad: 0.15 + Math.random() * 0.55, lag: Math.random() * 0.35 });
      pPos[i * 3] = start.x;
      pPos[i * 3 + 1] = start.y;
      pPos[i * 3 + 2] = start.z;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.24 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    this.root.add(group);
    let impacted = false;

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const fly = 0.45 / r.speed;
        blades.forEach((b) => {
          const t = Math.max(0, Math.min(1, (age - b.delay) / fly));
          b.m.position.lerpVectors(start, end, t);
          b.m.rotation.x += dt * 11 * r.speed;
          b.m.rotation.y += dt * 6;
          b.mat.opacity = t >= 1 ? Math.max(0, 1 - (age - b.delay - fly) / 0.32) : 0.92;
        });

        const arr = pGeo.attributes.position.array;
        for (let i = 0; i < pCount; i++) {
          const o = pOffsets[i];
          const t = Math.max(0, Math.min(1, (age - o.lag * 0.5) / (fly * 1.15)));
          const cx = THREE.MathUtils.lerp(start.x, end.x, t);
          const cy = THREE.MathUtils.lerp(start.y, end.y, t);
          const ang = o.a + age * 10 * r.speed;
          arr[i * 3] = cx + Math.cos(ang) * o.rad * 0.45;
          arr[i * 3 + 1] = cy + Math.sin(ang) * o.rad;
          arr[i * 3 + 2] = Math.cos(ang * 1.3) * o.rad * 0.5;
        }
        pGeo.attributes.position.needsUpdate = true;
        pMat.opacity = Math.max(0, 1 - age / r.duration);

        if (age >= fly * 0.95 && !impacted) {
          impacted = true;
          if (onImpact) onImpact();
        }
        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(THREE.MathUtils.lerp(start.x, end.x, Math.min(1, age / fly)), 1.15, 0.45);
        this.impactLight.intensity = 3.8 * Math.max(0, 1 - age / r.duration);
      },
      dispose: () => {
        this.root.remove(group);
        blades.forEach((b) => { b.geo.dispose(); b.mat.dispose(); });
        [pGeo, pMat].forEach((x) => x.dispose());
      },
    });
  }

  // 6. 破土冰晶/岩柱阵列（冰/雪/冷/冬/山/石）
  _spawnRisingPillars(targetPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const pillars = [];

    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2 + 0.3;
      const dist = i === 0 ? 0.05 : 0.46;
      const h = (i === 0 ? 1.55 : 0.95 + Math.random() * 0.45) * r.scale;
      const geo = new THREE.ConeGeometry(0.16 * r.scale, h, 5);
      const mat = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? r.c1 : r.c2,
        transparent: true,
        opacity: 0.88,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(targetPos.x + Math.cos(a) * dist, -h * 0.5, targetPos.z + Math.sin(a) * dist * 0.75);
      mesh.rotation.z = (Math.random() - 0.5) * 0.25;
      group.add(mesh);
      pillars.push({ mesh, geo, mat, h, delay: i * 0.045 });
    }

    const pCount = Math.min(200, r.count);
    const pPos = new Float32Array(pCount * 3);
    const vels = [];
    for (let i = 0; i < pCount; i++) {
      const a = Math.random() * Math.PI * 2;
      const rad = Math.random() * 0.65;
      pPos[i * 3] = targetPos.x + Math.cos(a) * rad;
      pPos[i * 3 + 1] = 0.08 + Math.random() * 0.3;
      pPos[i * 3 + 2] = targetPos.z + Math.sin(a) * rad * 0.7;
      vels.push(new THREE.Vector3((Math.random() - 0.5) * 1.1, 0.9 + Math.random() * 1.8, (Math.random() - 0.5) * 0.8));
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.30 * r.scale,
      map: tex,
      color: r.c2,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    this.root.add(group);
    if (onImpact) setTimeout(onImpact, 220);

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const fade = age > r.duration * 0.62 ? Math.max(0, 1 - (age - r.duration * 0.62) / (r.duration * 0.38)) : 1;
        pillars.forEach((p) => {
          const rise = Math.max(0, Math.min(1, (age - p.delay) / 0.22));
          const ease = 1 - Math.pow(1 - rise, 3);
          p.mesh.position.y = -p.h * 0.45 + ease * p.h * 0.92;
          p.mat.opacity = 0.86 * fade;
        });

        const arr = pGeo.attributes.position.array;
        for (let i = 0; i < pCount; i++) {
          arr[i * 3] += vels[i].x * dt;
          arr[i * 3 + 1] += vels[i].y * dt;
          arr[i * 3 + 2] += vels[i].z * dt;
          vels[i].y -= 0.75 * dt;
        }
        pGeo.attributes.position.needsUpdate = true;
        pMat.opacity = 0.95 * fade;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(targetPos.x, 1.0, 0.45);
        this.impactLight.intensity = 4.6 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        pillars.forEach((p) => { p.geo.dispose(); p.mat.dispose(); });
        [pGeo, pMat].forEach((x) => x.dispose());
      },
    });
  }

  // 7. 星辰/花瓣/爱心环绕群（爱/花/春天/星星/月亮）
  _spawnOrbitSwarms(fromPos, toPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const isSelf = r.target_mode === 'self';
    const centerStart = fromPos.clone().add(new THREE.Vector3(0, 1.12, 0.08));
    const centerEnd = (isSelf ? fromPos : toPos).clone().add(new THREE.Vector3(0, 1.12, 0.08));

    const pCount = Math.min(220, r.count);
    const pPos = new Float32Array(pCount * 3);
    const meta = [];
    for (let i = 0; i < pCount; i++) {
      meta.push({
        a: (i / pCount) * Math.PI * 10,
        rad: 0.35 + (i % 7) * 0.11,
        yOff: ((i / pCount) - 0.5) * 1.15,
        spd: 3.5 + (i % 5) * 0.7,
      });
      pPos[i * 3] = centerStart.x;
      pPos[i * 3 + 1] = centerStart.y;
      pPos[i * 3 + 2] = centerStart.z;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.33 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    const haloGeo = new THREE.TorusGeometry(0.68 * r.scale, 0.024, 10, 42);
    const haloMat = new THREE.MeshBasicMaterial({
      color: r.c2,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const halo = new THREE.Mesh(haloGeo, haloMat);
    halo.position.copy(centerStart);
    halo.rotation.x = Math.PI * 0.4;
    group.add(halo);

    this.root.add(group);
    let impacted = false;

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        const travel = isSelf ? 0 : Math.min(1, Math.max(0, (age - 0.18) / (0.45 / r.speed)));
        const cur = new THREE.Vector3().lerpVectors(centerStart, centerEnd, travel);
        halo.position.copy(cur);
        halo.rotation.z += dt * 4.2;
        halo.rotation.y += dt * 2.6;

        if ((isSelf ? age >= 0.25 : travel >= 1) && !impacted) {
          impacted = true;
          if (onImpact) onImpact();
        }

        const arr = pGeo.attributes.position.array;
        const burst = impacted && !isSelf ? (age - 0.63) * 1.9 : 0;
        for (let i = 0; i < pCount; i++) {
          const m = meta[i];
          const ang = m.a + age * m.spd * r.speed;
          const rad = m.rad + Math.max(0, burst);
          arr[i * 3] = cur.x + Math.cos(ang) * rad;
          arr[i * 3 + 1] = cur.y + m.yOff + Math.sin(age * 3 + i) * 0.14;
          arr[i * 3 + 2] = cur.z + Math.sin(ang) * rad * 0.65;
        }
        pGeo.attributes.position.needsUpdate = true;

        const fade = age > r.duration * 0.65 ? Math.max(0, 1 - (age - r.duration * 0.65) / (r.duration * 0.35)) : 1;
        pMat.opacity = 0.96 * fade;
        haloMat.opacity = 0.85 * fade;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(cur.x, 1.15, 0.45);
        this.impactLight.intensity = 4.2 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        [pGeo, pMat, haloGeo, haloMat].forEach((x) => x.dispose());
      },
    });
  }

  // 8. 地面递进震波脉冲（手机/信号/大地/冲击）
  _spawnGroundShatter(fromPos, toPos, r, tex, onImpact) {
    const group = new THREE.Group();
    const waves = [];
    for (let i = 0; i < 4; i++) {
      const frac = (i + 1) / 4;
      const wx = THREE.MathUtils.lerp(fromPos.x, toPos.x, frac);
      const geo = new THREE.RingGeometry(0.14, 0.28, 36);
      const mat = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? r.c1 : r.c2,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const m = new THREE.Mesh(geo, mat);
      m.rotation.x = -Math.PI / 2;
      m.position.set(wx, 0.04, 0);
      group.add(m);
      waves.push({ m, geo, mat, delay: i * 0.10 });
    }

    const pCount = Math.min(180, r.count);
    const pPos = new Float32Array(pCount * 3);
    const vels = [];
    for (let i = 0; i < pCount; i++) {
      const f = Math.random();
      pPos[i * 3] = THREE.MathUtils.lerp(fromPos.x, toPos.x, f);
      pPos[i * 3 + 1] = 0.06;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 0.6;
      vels.push(new THREE.Vector3((Math.random() - 0.5) * 1.4, 1.4 + Math.random() * 2.2, (Math.random() - 0.5) * 1.1));
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.27 * r.scale,
      map: tex,
      color: r.c1,
      transparent: true,
      opacity: 0.94,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(pGeo, pMat));

    this.root.add(group);
    let impacted = false;

    this.effects.push({
      age: 0,
      duration: r.duration,
      update: (dt, age) => {
        waves.forEach((w) => {
          const t = Math.max(0, age - w.delay);
          if (t > 0) {
            w.m.scale.setScalar(1 + t * 4.6 * r.speed);
            w.mat.opacity = Math.max(0, 0.95 - t * 1.5);
          }
        });
        if (age >= 0.34 && !impacted) {
          impacted = true;
          if (onImpact) onImpact();
        }
        const arr = pGeo.attributes.position.array;
        for (let i = 0; i < pCount; i++) {
          arr[i * 3] += vels[i].x * dt;
          arr[i * 3 + 1] = Math.max(0.04, arr[i * 3 + 1] + vels[i].y * dt);
          arr[i * 3 + 2] += vels[i].z * dt;
          vels[i].y -= 3.6 * dt;
        }
        pGeo.attributes.position.needsUpdate = true;
        const fade = Math.max(0, 1 - age / r.duration);
        pMat.opacity = 0.94 * fade;

        this.impactLight.color.copy(r.glow);
        this.impactLight.position.set(THREE.MathUtils.lerp(fromPos.x, toPos.x, Math.min(1, age / 0.45)), 0.75, 0.45);
        this.impactLight.intensity = 5.0 * fade;
      },
      dispose: () => {
        this.root.remove(group);
        waves.forEach((w) => { w.geo.dispose(); w.mat.dispose(); });
        [pGeo, pMat].forEach((x) => x.dispose());
      },
    });
  }

  update(dt) {
    for (let i = this.effects.length - 1; i >= 0; i--) {
      const fx = this.effects[i];
      fx.age += dt;
      if (fx.age >= fx.duration) {
        fx.dispose();
        this.effects.splice(i, 1);
      } else {
        fx.update(dt, fx.age);
      }
    }
    if (this.effects.length === 0 && this.impactLight.intensity > 0.01) {
      this.impactLight.intensity = Math.max(0, this.impactLight.intensity - dt * 7);
    }
  }
}
