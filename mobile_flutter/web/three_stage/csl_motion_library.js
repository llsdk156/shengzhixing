/**
 * 「声之形」V3 国标精校 3D 手语骨骼运动引擎
 * - 统一兼容中国真人写实 PBR 模型（cn_real_female.glb / cn_real_male.glb）与保留的 3 套动漫 VRM；
 * - 解析二连杆臂部 IK（Analytic 2-Bone IK）+ 自标定 3 轴解剖级掌心/指尖朝向四元数求解（palmNormal + fingerDir）；
 * - 30 节独立指骨弯曲 + 指缝展开/并拢/交叉（R/十/V）+ 拇指对掌求解，数学级前胸净空与防穿模包络；
 * - 100% 国标精校：26 个《汉语手指字母方案》A~Z + 0~10 中国标准数字 + 100+ 《国家通用手语词典》核心手势。
 */
import * as THREE from 'three';

// 24 种国标精校手形定义（curl: 0=全伸直 ~ 1=握紧；spread: 指缝张开/负值=交叉；thumbOpp: 拇指对掌内扣度）
export const HANDSHAPES = {
  relaxed:   { thumb: 0.20, index: 0.22, middle: 0.26, ring: 0.30, little: 0.34, spread:  0.04, thumbOpp: 0.15 },
  open:      { thumb: 0.05, index: 0.02, middle: 0.02, ring: 0.03, little: 0.05, spread:  0.16, thumbOpp: 0.00 },
  flat:      { thumb: 0.16, index: 0.01, middle: 0.01, ring: 0.01, little: 0.02, spread: -0.02, thumbOpp: 0.22 },
  flatB:     { thumb: 0.72, index: 0.01, middle: 0.01, ring: 0.01, little: 0.02, spread: -0.02, thumbOpp: 0.85 },
  fist:      { thumb: 0.74, index: 0.95, middle: 0.96, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.72 },
  fistS:     { thumb: 0.82, index: 0.96, middle: 0.96, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.92 },
  fistT:     { thumb: 0.52, index: 0.92, middle: 0.96, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.65 },
  point:     { thumb: 0.72, index: 0.02, middle: 0.94, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.65 },
  letterD:   { thumb: 0.56, index: 0.02, middle: 0.76, ring: 0.80, little: 0.82, spread:  0.00, thumbOpp: 0.72 },
  thumbUp:   { thumb: 0.03, index: 0.94, middle: 0.96, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.08 },
  thankBent: { thumb: 0.46, index: 0.94, middle: 0.96, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.12 },
  peace:     { thumb: 0.74, index: 0.02, middle: 0.02, ring: 0.95, little: 0.96, spread:  0.18, thumbOpp: 0.68 },
  twoTight:  { thumb: 0.74, index: 0.02, middle: 0.02, ring: 0.95, little: 0.96, spread: -0.02, thumbOpp: 0.68 },
  letterK:   { thumb: 0.28, index: 0.02, middle: 0.18, ring: 0.95, little: 0.96, spread:  0.14, thumbOpp: 0.45 },
  crossR:    { thumb: 0.74, index: 0.03, middle: 0.05, ring: 0.95, little: 0.96, spread: -0.14, thumbOpp: 0.68 },
  three:     { thumb: 0.72, index: 0.03, middle: 0.03, ring: 0.03, little: 0.94, spread:  0.14, thumbOpp: 0.66 },
  threeCN:   { thumb: 0.76, index: 0.92, middle: 0.03, ring: 0.03, little: 0.03, spread:  0.12, thumbOpp: 0.72 },
  four:      { thumb: 0.80, index: 0.02, middle: 0.02, ring: 0.02, little: 0.03, spread:  0.09, thumbOpp: 0.82 },
  six:       { thumb: 0.04, index: 0.94, middle: 0.96, ring: 0.96, little: 0.03, spread:  0.12, thumbOpp: 0.04 },
  love:      { thumb: 0.04, index: 0.03, middle: 0.95, ring: 0.96, little: 0.03, spread:  0.12, thumbOpp: 0.05 },
  ok:        { thumb: 0.56, index: 0.66, middle: 0.04, ring: 0.05, little: 0.06, spread:  0.12, thumbOpp: 0.68 },
  cup:       { thumb: 0.36, index: 0.48, middle: 0.50, ring: 0.52, little: 0.54, spread:  0.01, thumbOpp: 0.36 },
  letterO:   { thumb: 0.58, index: 0.66, middle: 0.68, ring: 0.70, little: 0.72, spread: -0.01, thumbOpp: 0.64 },
  letterE:   { thumb: 0.70, index: 0.72, middle: 0.74, ring: 0.76, little: 0.78, spread: -0.02, thumbOpp: 0.76 },
  pinch:     { thumb: 0.50, index: 0.54, middle: 0.56, ring: 0.88, little: 0.92, spread:  0.00, thumbOpp: 0.62 },
  pinch5:    { thumb: 0.48, index: 0.52, middle: 0.52, ring: 0.54, little: 0.56, spread: -0.02, thumbOpp: 0.58 },
  hook:      { thumb: 0.74, index: 0.56, middle: 0.95, ring: 0.96, little: 0.96, spread:  0.00, thumbOpp: 0.65 },
  pinky:     { thumb: 0.78, index: 0.95, middle: 0.96, ring: 0.96, little: 0.03, spread:  0.02, thumbOpp: 0.70 },
  eight:     { thumb: 0.04, index: 0.03, middle: 0.95, ring: 0.96, little: 0.96, spread:  0.12, thumbOpp: 0.04 },
};

// 100% 严格对照国家标准《汉语手指字母方案》26 个拼音字母（含精确掌心朝向、指尖方向与动态 J/Z 轨迹）
export const PINYIN_LETTER_SPECS = {
  a: { hand: 'thumbUp',  palm: 'out',    dir: 'up' },
  b: { hand: 'flatB',    palm: 'out',    dir: 'up' },
  c: { hand: 'cup',      palm: 'inward', dir: 'up' },
  d: { hand: 'letterD',  palm: 'out',    dir: 'up' },
  e: { hand: 'letterE',  palm: 'out',    dir: 'up' },
  f: { hand: 'ok',       palm: 'out',    dir: 'up' },
  g: { hand: 'point',    palm: 'in',     dir: 'inward' },
  h: { hand: 'twoTight', palm: 'in',     dir: 'inward' },
  i: { hand: 'pinky',    palm: 'out',    dir: 'up' },
  j: { hand: 'pinky',    palm: 'in',     dir: 'up',     motion: 'j_arc' },
  k: { hand: 'letterK',  palm: 'out',    dir: 'up' },
  l: { hand: 'eight',    palm: 'out',    dir: 'up' },
  m: { hand: 'three',    palm: 'in',     dir: 'down' },
  n: { hand: 'twoTight', palm: 'in',     dir: 'down' },
  o: { hand: 'letterO',  palm: 'inward', dir: 'up' },
  p: { hand: 'letterK',  palm: 'down',   dir: 'out' },
  q: { hand: 'pinch',    palm: 'down',   dir: 'down' },
  r: { hand: 'crossR',   palm: 'out',    dir: 'up' },
  s: { hand: 'fistS',    palm: 'out',    dir: 'up' },
  t: { hand: 'fistT',    palm: 'out',    dir: 'up' },
  u: { hand: 'twoTight', palm: 'out',    dir: 'up' },
  v: { hand: 'peace',    palm: 'out',    dir: 'up' },
  w: { hand: 'three',    palm: 'out',    dir: 'up' },
  x: { hand: 'hook',     palm: 'out',    dir: 'up' },
  y: { hand: 'six',      palm: 'out',    dir: 'up' },
  z: { hand: 'point',    palm: 'out',    dir: 'up',     motion: 'z_trace' },
};

function resolveAnatomicalDir(spec, side, vecLeft, vecUp, vecFwd) {
  if (Array.isArray(spec)) {
    const v = new THREE.Vector3()
      .addScaledVector(vecLeft, spec[0] || 0)
      .addScaledVector(vecUp, spec[1] || 0)
      .addScaledVector(vecFwd, spec[2] || 0);
    return v.lengthSq() > 1e-5 ? v.normalize() : vecFwd.clone();
  }
  const s = side === 'left' ? 1 : -1; // +1 = toward left side, -1 = toward right side
  switch (spec) {
    case 'out':      return vecFwd.clone();
    case 'in':       return vecFwd.clone().negate();
    case 'up':       return vecUp.clone();
    case 'down':     return vecUp.clone().negate();
    case 'inward':   return vecLeft.clone().multiplyScalar(-s); // toward body midline
    case 'outward':  return vecLeft.clone().multiplyScalar(s);  // away from body midline
    case 'left':     return vecLeft.clone();
    case 'right':    return vecLeft.clone().negate();
    case 'upOut':    return vecUp.clone().multiplyScalar(0.72).addScaledVector(vecFwd, 0.70).normalize();
    case 'downOut':  return vecUp.clone().multiplyScalar(-0.65).addScaledVector(vecFwd, 0.76).normalize();
    case 'upIn':     return vecUp.clone().multiplyScalar(0.76).addScaledVector(vecFwd, -0.65).normalize();
    case 'inDown':   return vecLeft.clone().multiplyScalar(-s * 0.72).addScaledVector(vecUp, -0.69).normalize();
    case 'inUp':     return vecLeft.clone().multiplyScalar(-s * 0.72).addScaledVector(vecUp, 0.69).normalize();
    default:         return vecFwd.clone();
  }
}

/**
 * 统一骨骼适配器：
 * - 自动识别 Avaturn/AvatarSDK/Mixamo `.glb` 与 VRM 1.0/0.x 全部核心骨骼与 30 节指骨；
 * - 自标定左右手掌骨本地正交基（localFingerDir / localPalmNormal / localRadialDir），
 *   使 3 轴解剖级手腕与掌心朝向在所有模型上数学 100% 精确一致！
 */
export class UnifiedHumanoidRig {
  constructor(root, vrm = null) {
    this.root = root;
    this.vrm = vrm;
    this.bones = {};
    this.restLocalQuat = {};
    this.fingerAxes = {};
    this.fingerSplayAxes = {};
    this.handRestBasis = {}; // { left: Matrix3, right: Matrix3 } in hand-local space
    this.morphTargets = [];
    this._bindBones();
    this._calibrateGeometry();
  }

  _findNodeByNames(candidates) {
    if (this.vrm?.humanoid) {
      for (const name of candidates) {
        const n = this.vrm.humanoid.getNormalizedBoneNode(name);
        if (n) return n;
      }
    }
    let found = null;
    const lowerSet = candidates.map((c) => c.toLowerCase());
    this.root.traverse((obj) => {
      if (found) return;
      const nm = (obj.name || '').toLowerCase();
      for (const cand of lowerSet) {
        if (nm === cand || nm.endsWith(':' + cand) || nm.endsWith('_' + cand)) {
          found = obj;
          return;
        }
      }
    });
    return found;
  }

  _bindBones() {
    const mapSpec = {
      hips:          ['hips', 'Hips', 'mixamorigHips'],
      spine:         ['spine', 'Spine', 'mixamorigSpine'],
      chest:         ['chest', 'Spine1', 'Spine2', 'mixamorigSpine1'],
      neck:          ['neck', 'Neck', 'Neck1', 'mixamorigNeck'],
      head:          ['head', 'Head', 'mixamorigHead'],
      leftShoulder:  ['leftShoulder', 'LeftShoulder', 'mixamorigLeftShoulder'],
      leftUpperArm:  ['leftUpperArm', 'LeftArm', 'mixamorigLeftArm'],
      leftLowerArm:  ['leftLowerArm', 'LeftForeArm', 'LeftForeArm1', 'mixamorigLeftForeArm'],
      leftHand:      ['leftHand', 'LeftHand', 'mixamorigLeftHand'],
      rightShoulder: ['rightShoulder', 'RightShoulder', 'mixamorigRightShoulder'],
      rightUpperArm: ['rightUpperArm', 'RightArm', 'mixamorigRightArm'],
      rightLowerArm: ['rightLowerArm', 'RightForeArm', 'RightForeArm1', 'mixamorigRightForeArm'],
      rightHand:     ['rightHand', 'RightHand', 'mixamorigRightHand'],
    };

    const fingerSpecs = [
      ['Thumb',  ['Metacarpal', 'Proximal', 'Distal'],      ['Thumb1', 'Thumb2', 'Thumb3']],
      ['Index',  ['Proximal', 'Intermediate', 'Distal'],    ['Index1', 'Index2', 'Index3']],
      ['Middle', ['Proximal', 'Intermediate', 'Distal'],    ['Middle1', 'Middle2', 'Middle3']],
      ['Ring',   ['Proximal', 'Intermediate', 'Distal'],    ['Ring1', 'Ring2', 'Ring3']],
      ['Little', ['Proximal', 'Intermediate', 'Distal'],    ['Pinky1', 'Pinky2', 'Pinky3']],
    ];
    for (const [sideLow, sideCap] of [['left', 'Left'], ['right', 'Right']]) {
      for (const [fCap, vrmSegs, mixSegs] of fingerSpecs) {
        for (let i = 0; i < 3; i++) {
          const key = `${sideLow}${fCap}${i + 1}`;
          mapSpec[key] = [
            `${sideLow}${fCap}${vrmSegs[i]}`,
            `${sideCap}Hand${mixSegs[i]}`,
            `mixamorig${sideCap}Hand${mixSegs[i]}`,
          ];
        }
      }
    }

    for (const [key, names] of Object.entries(mapSpec)) {
      const node = this._findNodeByNames(names);
      if (node) {
        this.bones[key] = node;
        this.restLocalQuat[key] = node.quaternion.clone();
      }
    }

    this.root.traverse((obj) => {
      if (obj.isMesh && obj.morphTargetDictionary && obj.morphTargetInfluences) {
        this.morphTargets.push(obj);
      }
    });
  }

  _calibrateGeometry() {
    this.root.updateMatrixWorld(true);
    const wp = (k) => {
      const b = this.bones[k];
      return b ? new THREE.Vector3().setFromMatrixPosition(b.matrixWorld) : null;
    };

    const rootInv = new THREE.Matrix4().copy(this.root.matrixWorld).invert();
    const toRoot = (v) => (v ? v.clone().applyMatrix4(rootInv) : new THREE.Vector3());

    const lS = toRoot(wp('leftUpperArm'));
    const lE = toRoot(wp('leftLowerArm'));
    const lH = toRoot(wp('leftHand'));
    const rS = toRoot(wp('rightUpperArm'));
    const rE = toRoot(wp('rightLowerArm'));
    const rH = toRoot(wp('rightHand'));
    const headP = toRoot(wp('head'));

    this.leftUpperLen = lS && lE ? Math.max(0.18, lS.distanceTo(lE)) : 0.27;
    this.leftLowerLen = lE && lH ? Math.max(0.18, lE.distanceTo(lH)) : 0.25;
    this.rightUpperLen = rS && rE ? Math.max(0.18, rS.distanceTo(rE)) : 0.27;
    this.rightLowerLen = rE && rH ? Math.max(0.18, rE.distanceTo(rH)) : 0.25;

    this.chestCenterY = lS && rS ? (lS.y + rS.y) * 0.5 - 0.14 : 1.24;
    this.headY = headP ? headP.y : 1.50;
    this.shoulderHalfW = lS && rS ? Math.max(0.14, Math.abs(lS.x - rS.x) * 0.5) : 0.18;

    // 计算当前角色的世界前向 / 上方，用来无歧义标定每只手掌的真实掌心法线！
    const rootQ = new THREE.Quaternion();
    this.root.getWorldQuaternion(rootQ);
    const localFwdSign = this.vrm ? -1 : 1;
    const charFwdW = new THREE.Vector3(0, 0, localFwdSign).applyQuaternion(rootQ).normalize();
    const charUpW = new THREE.Vector3(0, 1, 0);
    const charLeftW = new THREE.Vector3().crossVectors(charUpW, charFwdW).normalize();

    const sides = ['left', 'right'];
    const fNames = ['Thumb', 'Index', 'Middle', 'Ring', 'Little'];
    for (const side of sides) {
      const handNode = this.bones[`${side}Hand`];
      if (!handNode) continue;

      const handPos = wp(`${side}Hand`);
      const mid1Pos = wp(`${side}Middle1`);
      const idx1Pos = wp(`${side}Index1`);
      const pnk1Pos = wp(`${side}Little1`);
      const forePos = wp(`${side}LowerArm`);

      // 1. 标定手掌在手腕骨骼本地空间的标准正交基：[localFinger, localPalm, localSide]
      const fingerW = mid1Pos
        ? mid1Pos.clone().sub(handPos).normalize()
        : (forePos ? handPos.clone().sub(forePos).normalize() : charLeftW.clone().multiplyScalar(side === 'left' ? 1 : -1));

      let thumbSideW = idx1Pos && pnk1Pos
        ? idx1Pos.clone().sub(pnk1Pos).normalize()
        : charFwdW.clone();
      // 正交化 thumbSideW
      thumbSideW.addScaledVector(fingerW, -thumbSideW.dot(fingerW)).normalize();

      // 右手定则确定掌心法线：左手 finger × thumbSide 朝向掌心，右手 thumbSide × finger 朝向掌心
      let palmW = side === 'left'
        ? new THREE.Vector3().crossVectors(fingerW, thumbSideW).normalize()
        : new THREE.Vector3().crossVectors(thumbSideW, fingerW).normalize();

      // 物理自检：标准 T-pose / A-pose 下掌心必朝向身体内侧或下方（绝不朝正上方 +Y 或远离身体！）
      const expectedInward = charLeftW.clone().multiplyScalar(side === 'left' ? -1 : 1);
      const expectedDownIn = expectedInward.clone().multiplyScalar(0.6).addScaledVector(charUpW, -0.8).normalize();
      if (palmW.dot(expectedDownIn) < 0) {
        palmW.negate();
      }
      const orthoSideW = new THREE.Vector3().crossVectors(fingerW, palmW).normalize();

      const handWorldQ = new THREE.Quaternion();
      handNode.getWorldQuaternion(handWorldQ);
      const invHandQ = handWorldQ.clone().invert();
      const localFinger = fingerW.clone().applyQuaternion(invHandQ).normalize();
      const localPalm = palmW.clone().applyQuaternion(invHandQ).normalize();
      const localSide = orthoSideW.clone().applyQuaternion(invHandQ).normalize();
      const restBasis = new THREE.Matrix4().makeBasis(localFinger, localPalm, localSide);
      this.handRestBasis[side] = {
        basisInv: restBasis.clone().transpose(), // orthonormal -> transpose = inverse
        palmW,
      };

      // 2. 用真实的掌心法线 palmW 精确标定每一节指骨的弯曲轴（flexion）与指缝张合轴（splay）！
      for (const f of fNames) {
        for (let i = 1; i <= 3; i++) {
          const b = this.bones[`${side}${f}${i}`];
          if (!b) continue;
          const bPos = new THREE.Vector3().setFromMatrixPosition(b.matrixWorld);
          const nextB = this.bones[`${side}${f}${i + 1}`] || b.children?.[0];
          const childPos = nextB
            ? new THREE.Vector3().setFromMatrixPosition(nextB.matrixWorld)
            : bPos.clone().addScaledVector(fingerW, 0.04);
          const boneDirW = childPos.clone().sub(bPos).normalize();
          if (boneDirW.lengthSq() < 1e-4) continue;

          // 向掌心 palmW 方向卷曲的精确右手旋转轴 = palmW × boneDirW（使 +angle 严格将指尖弯向掌心！）
          let bendW = new THREE.Vector3().crossVectors(palmW, boneDirW);
          if (bendW.lengthSq() < 1e-4) bendW = orthoSideW.clone();
          else bendW.normalize();

          // 校验：围绕 bendW 旋转 +0.3rad 时，boneDirW 应向 palmW 靠近
          const testRot = boneDirW.clone().applyAxisAngle(bendW, 0.3);
          if (testRot.dot(palmW) < boneDirW.dot(palmW)) {
            bendW.negate();
          }

          const bWorldQ = new THREE.Quaternion();
          b.getWorldQuaternion(bWorldQ);
          const invBQ = bWorldQ.clone().invert();
          this.fingerAxes[`${side}${f}${i}`] = bendW.clone().applyQuaternion(invBQ).normalize();
          this.fingerSplayAxes[`${side}${f}${i}`] = palmW.clone().applyQuaternion(invBQ).normalize();
        }
      }
    }
  }

  /**
   * 写入 ARKit / VRM 通用自然面部微表情（眨眼 / 微笑 / 扬眉疑问 / 蹙眉）
   */
  setExpressions({ blink = 0, smile = 0.18, browUp = 0, browDown = 0 }) {
    if (this.vrm?.expressionManager) {
      this.vrm.expressionManager.setValue('blink', blink);
      this.vrm.expressionManager.setValue('happy', smile);
      this.vrm.expressionManager.setValue('surprised', browUp * 0.6);
      this.vrm.expressionManager.setValue('angry', browDown * 0.7);
      return;
    }
    for (const mesh of this.morphTargets) {
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;
      const setM = (keys, val) => {
        for (const k of keys) {
          if (dict[k] !== undefined) inf[dict[k]] = THREE.MathUtils.clamp(val, 0, 1);
        }
      };
      setM(['eyeBlinkLeft', 'eyeBlinkRight', 'eyesClosed'], blink);
      setM(['mouthSmileLeft', 'mouthSmileRight', 'mouthSmile'], smile);
      setM(['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'], browUp);
      setM(['browDownLeft', 'browDownRight'], browDown);
    }
  }

  /**
   * 严格解析二连杆臂部 IK（Law of Cosines）+ 3 轴解剖级掌心/指尖朝向四元数锁定！
   */
  _solveArmWorldIK(side, targetWorld, poleWorld, handSpec, vecLeft, vecUp, vecFwd, alpha) {
    const uKey = `${side}UpperArm`;
    const lKey = `${side}LowerArm`;
    const hKey = `${side}Hand`;
    const upper = this.bones[uKey];
    const lower = this.bones[lKey];
    const hand = this.bones[hKey];
    if (!upper || !lower || !hand) return;

    this.root.updateMatrixWorld(true);
    const S = new THREE.Vector3().setFromMatrixPosition(upper.matrixWorld);
    const E0 = new THREE.Vector3().setFromMatrixPosition(lower.matrixWorld);
    const H0 = new THREE.Vector3().setFromMatrixPosition(hand.matrixWorld);

    const L1 = Math.max(0.18, S.distanceTo(E0));
    const L2 = Math.max(0.18, E0.distanceTo(H0));

    const toT = targetWorld.clone().sub(S);
    const maxR = (L1 + L2) * 0.96;
    const minR = Math.abs(L1 - L2) + 0.08;
    const dist = THREE.MathUtils.clamp(toT.length(), minR, maxR);
    const dirST = toT.normalize();

    const cosAngle = THREE.MathUtils.clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -0.99, 0.99);
    const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle));

    const poleDir = poleWorld.clone().sub(S);
    const proj = dirST.clone().multiplyScalar(poleDir.dot(dirST));
    const bendAxis = poleDir.sub(proj);
    if (bendAxis.lengthSq() < 1e-5) bendAxis.set(0, -1, 0);
    bendAxis.normalize();

    const E_target = S.clone()
      .addScaledVector(dirST, L1 * cosAngle)
      .addScaledVector(bendAxis, L1 * sinAngle);

    // 1. 旋转大臂指向 E_target
    const curDirU = E0.clone().sub(S).normalize();
    const desDirU = E_target.clone().sub(S).normalize();
    const deltaWorldU = new THREE.Quaternion().setFromUnitVectors(curDirU, desDirU);
    const curWorldQU = new THREE.Quaternion();
    upper.getWorldQuaternion(curWorldQU);
    const targetWorldQU = deltaWorldU.multiply(curWorldQU);
    const parentWorldQU = new THREE.Quaternion();
    upper.parent.getWorldQuaternion(parentWorldQU);
    const targetLocalQU = parentWorldQU.invert().multiply(targetWorldQU);
    upper.quaternion.slerp(targetLocalQU, alpha);

    // 更新前臂世界位置
    upper.updateMatrixWorld(true);
    const E1 = new THREE.Vector3().setFromMatrixPosition(lower.matrixWorld);
    const H1 = new THREE.Vector3().setFromMatrixPosition(hand.matrixWorld);

    // 2. 旋转前臂指向 targetWorld
    const curDirL = H1.clone().sub(E1).normalize();
    const desDirL = targetWorld.clone().sub(E1).normalize();
    const deltaWorldL = new THREE.Quaternion().setFromUnitVectors(curDirL, desDirL);
    const curWorldQL = new THREE.Quaternion();
    lower.getWorldQuaternion(curWorldQL);
    const targetWorldQL = deltaWorldL.multiply(curWorldQL);
    const parentWorldQL = new THREE.Quaternion();
    lower.parent.getWorldQuaternion(parentWorldQL);
    const targetLocalQL = parentWorldQL.invert().multiply(targetWorldQL);
    lower.quaternion.slerp(targetLocalQL, alpha);

    // 3. 精确 3 轴手腕与掌心朝向求解（当激活手语且指定 palm 或 dir 时启用精确解剖定向！）
    lower.updateMatrixWorld(true);
    const restH = this.restLocalQuat[hKey];
    const basisInfo = this.handRestBasis[side];
    if (handSpec.active !== false && basisInfo && (handSpec.palm || handSpec.dir)) {
      const desPalmW = resolveAnatomicalDir(handSpec.palm || 'out', side, vecLeft, vecUp, vecFwd);
      let desFingerW = resolveAnatomicalDir(handSpec.dir || 'up', side, vecLeft, vecUp, vecFwd);
      // 防止指尖向量与掌心法线共线，做施密特正交化
      if (Math.abs(desFingerW.dot(desPalmW)) > 0.94) {
        const fallback = Math.abs(desPalmW.y) < 0.8 ? vecUp : vecFwd;
        desFingerW = fallback.clone().addScaledVector(desPalmW, -fallback.dot(desPalmW)).normalize();
      } else {
        desFingerW.addScaledVector(desPalmW, -desFingerW.dot(desPalmW)).normalize();
      }
      // 应用额外 roll 偏转（如挥手、画弧微旋）
      if (handSpec.roll) {
        desFingerW.applyAxisAngle(desPalmW, handSpec.roll).normalize();
      }
      const desSideW = new THREE.Vector3().crossVectors(desFingerW, desPalmW).normalize();
      const targetWorldBasis = new THREE.Matrix4().makeBasis(desFingerW, desPalmW, desSideW);
      // targetWorldRot = targetWorldBasis * restBasis^-1
      const targetWorldMat = targetWorldBasis.multiply(basisInfo.basisInv);
      const targetWorldQH = new THREE.Quaternion().setFromRotationMatrix(targetWorldMat);
      const parentWorldQH = new THREE.Quaternion();
      hand.parent.getWorldQuaternion(parentWorldQH);
      const targetLocalQH = parentWorldQH.invert().multiply(targetWorldQH);
      hand.quaternion.slerp(targetLocalQH, alpha);
    } else if (restH) {
      const rollQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, handSpec.roll || 0));
      const targetH = restH.clone().multiply(rollQ);
      hand.quaternion.slerp(targetH, alpha);
    }
  }

  _applyFingers(side, shapeName, alpha) {
    const shape = HANDSHAPES[shapeName] || HANDSHAPES.relaxed;
    const spread = shape.spread ?? 0.04;
    const thumbOpp = shape.thumbOpp ?? 0.15;
    const sideSign = side === 'left' ? 1 : -1;

    // 每根手指相对中指的展开系数（spread < 0 时如 crossR 让食指与中指自然交叉！）
    const spreadWeights = {
      Thumb:  0.0,
      Index:  1.15 * sideSign,
      Middle: (spread < -0.05 ? -0.90 : -0.10) * sideSign,
      Ring:  -0.85 * sideSign,
      Little: -1.45 * sideSign,
    };

    const fMap = [
      ['Thumb',  shape.thumb  ?? 0.2, [0.42, 0.56, 0.70]],
      ['Index',  shape.index  ?? 0.2, [1.08, 1.22, 0.92]],
      ['Middle', shape.middle ?? 0.2, [1.08, 1.22, 0.92]],
      ['Ring',   shape.ring   ?? 0.2, [1.08, 1.22, 0.92]],
      ['Little', shape.little ?? 0.2, [1.05, 1.18, 0.90]],
    ];
    for (const [fName, curl, mults] of fMap) {
      for (let i = 1; i <= 3; i++) {
        const key = `${side}${fName}${i}`;
        const bone = this.bones[key];
        const restQ = this.restLocalQuat[key];
        const axis = this.fingerAxes[key];
        if (!bone || !restQ || !axis) continue;

        const angle = curl * mults[i - 1];
        const qCurl = new THREE.Quaternion().setFromAxisAngle(axis, angle);
        const targetQ = restQ.clone().multiply(qCurl);

        // 第 1 掌指关节（Proximal）叠加指缝张开/并拢/交叉与拇指对掌内扣
        const sAxis = this.fingerSplayAxes[key];
        if (i === 1 && sAxis) {
          if (fName === 'Thumb' && thumbOpp > 0.01) {
            const qOpp = new THREE.Quaternion().setFromAxisAngle(sAxis, -thumbOpp * 0.62 * sideSign);
            targetQ.multiply(qOpp);
          } else if (fName !== 'Thumb' && Math.abs(spread) > 0.005) {
            const sAngle = spread * (spreadWeights[fName] || 0);
            const qSpread = new THREE.Quaternion().setFromAxisAngle(sAxis, sAngle);
            targetQ.multiply(qSpread);
          }
        }
        bone.quaternion.slerp(targetQ, alpha);
      }
    }
  }

  /**
   * 施加高层次人体局部坐标姿态（自动转换至当前角色世界朝向 + 硬性前胸与双手防穿模安全包络）
   */
  applyBodyPose(bodyPose, dt, speed = 10.5) {
    const alpha = 1 - Math.exp(-speed * Math.min(dt, 0.05));

    const applyAdditiveEuler = (key, eulerArr) => {
      const b = this.bones[key];
      const rest = this.restLocalQuat[key];
      if (!b || !rest) return;
      const qAdd = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(eulerArr[0] || 0, eulerArr[1] || 0, eulerArr[2] || 0),
      );
      b.quaternion.slerp(rest.clone().multiply(qAdd), alpha);
    };
    if (bodyPose.spine) applyAdditiveEuler('spine', bodyPose.spine);
    if (bodyPose.chest) applyAdditiveEuler('chest', bodyPose.chest);
    if (bodyPose.head) applyAdditiveEuler('head', bodyPose.head);

    this.root.updateMatrixWorld(true);
    const rootPos = new THREE.Vector3().setFromMatrixPosition(this.root.matrixWorld);
    const rootQuat = new THREE.Quaternion();
    this.root.getWorldQuaternion(rootQuat);

    const localFwdSign = this.vrm ? -1 : 1;
    const vecFwd = new THREE.Vector3(0, 0, localFwdSign).applyQuaternion(rootQuat).normalize();
    const vecUp = new THREE.Vector3(0, 1, 0);
    const vecLeft = new THREE.Vector3().crossVectors(vecUp, vecFwd).normalize();

    const lSpec = bodyPose.left || { pos: [0.16, -0.34, 0.14], hand: 'relaxed', active: false };
    const rSpec = bodyPose.right || { pos: [-0.16, -0.34, 0.14], hand: 'relaxed', active: false };

    // ========== 硬性物理防穿模安全包络（Anti-Clipping Envelope） ==========
    const lp = [...lSpec.pos];
    const rp = [...rSpec.pos];

    // 1. 胸前安全净空：高位面部微触（下巴/额/耳）允许至 21cm（头比胸窄且偏后），胸前保持至少 24cm 净空
    const lMinZ = lSpec.active === false ? 0.12 : (lp[1] > 0.16 ? 0.21 : 0.24);
    const rMinZ = rSpec.active === false ? 0.12 : (rp[1] > 0.16 ? 0.21 : 0.24);
    lp[2] = Math.max(lp[2], lMinZ);
    rp[2] = Math.max(rp[2], rMinZ);

    // 2. 防止左右手掌在同一高度/深度互相穿插（除非显式声明 allowTouch 如搭脉/十字/屋顶）
    const minSep = bodyPose.allowTouch ? 0.055 : 0.085;
    const dy = Math.abs(lp[1] - rp[1]);
    const dz = Math.abs(lp[2] - rp[2]);
    if (dy < 0.075 && dz < 0.075 && (lp[0] - rp[0]) < minSep) {
      const midX = (lp[0] + rp[0]) * 0.5;
      lp[0] = midX + minSep * 0.52;
      rp[0] = midX - minSep * 0.52;
    }

    // 3. 限制跨中线最大幅度，防止前臂斜切穿过胸廓
    lp[0] = THREE.MathUtils.clamp(lp[0], -0.06, 0.44);
    rp[0] = THREE.MathUtils.clamp(rp[0], -0.44, 0.06);

    const toWorld = (p) => rootPos.clone()
      .addScaledVector(vecLeft, p[0])
      .addScaledVector(vecUp, this.chestCenterY + p[1])
      .addScaledVector(vecFwd, p[2]);

    const lTargetW = toWorld(lp);
    const rTargetW = toWorld(rp);

    const lPoleW = toWorld([lSpec.active === false ? 0.28 : 0.40, -0.34, -0.05]);
    const rPoleW = toWorld([rSpec.active === false ? -0.28 : -0.40, -0.34, -0.05]);

    this._solveArmWorldIK('left', lTargetW, lPoleW, lSpec, vecLeft, vecUp, vecFwd, alpha);
    this._solveArmWorldIK('right', rTargetW, rPoleW, rSpec, vecLeft, vecUp, vecFwd, alpha);
    this._applyFingers('left', lSpec.hand || 'relaxed', alpha);
    this._applyFingers('right', rSpec.hand || 'relaxed', alpha);
  }
}

const IDLE_L = { pos: [0.18, -0.30, 0.14], hand: 'relaxed', active: false };
const IDLE_R = { pos: [-0.18, -0.30, 0.14], hand: 'relaxed', active: false };

// ================= 高自然度待机与战斗待机 =================
export function buildIdlePose(t) {
  const b = Math.sin(t * 1.45);
  return {
    spine: [b * 0.012, Math.sin(t * 0.6) * 0.015, 0],
    chest: [b * 0.015, 0, 0],
    head:  [Math.sin(t * 0.55) * 0.02, Math.sin(t * 0.38) * 0.03, Math.sin(t * 0.48) * 0.012],
    left:  { pos: [0.16, -0.34 + b * 0.01, 0.14], hand: 'relaxed', active: false },
    right: { pos: [-0.16, -0.34 + b * 0.01, 0.14], hand: 'relaxed', active: false },
    expr:  { smile: 0.24 },
  };
}

export function buildBattleIdlePose(t, isPlayer) {
  const b = Math.sin(t * 2.5 + (isPlayer ? 0 : 1.5));
  return {
    spine: [0.05 + b * 0.02, 0, 0],
    chest: [0.03 + b * 0.015, 0, 0],
    head:  [0.02, 0, 0],
    left:  { pos: [0.16, -0.02 + b * 0.02, 0.32], hand: 'open', palm: 'out', dir: 'up', active: true },
    right: { pos: [-0.14, 0.04 - b * 0.02, 0.36], hand: 'fist', palm: 'inward', dir: 'up', active: true },
    expr:  { smile: 0.0, browDown: 0.32 },
  };
}

// ================= 100+ 严格对照《国家通用手语词典》精准 3D 手语动作库 =================
const CSL_IK_GENERATORS = {
  // ---------- 1. 问候礼貌与社交 ----------
  nihao: (p) => {
    // 国标《国家通用手语词典》「你好」：前半拍右手食指指向对方（你），后半拍竖大拇指礼貌微举（好）+ 微笑点头
    if (p < 0.42) {
      const s = Math.sin((p / 0.42) * Math.PI);
      return {
        head: [0.02 * s, 0, 0],
        left: IDLE_L,
        right: { pos: [-0.10, 0.08, 0.30 + s * 0.09], hand: 'point', palm: 'inward', dir: 'out', active: true },
        expr: { smile: 0.42 },
      };
    }
    const q = (p - 0.42) / 0.58;
    const lift = Math.sin(q * Math.PI) * 0.05;
    return {
      head: [0.06 * Math.sin(q * Math.PI), 0, 0.02],
      left: IDLE_L,
      right: { pos: [-0.14, 0.10 + lift, 0.31], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
      expr: { smile: 0.56 },
    };
  },
  zaoshanghao: (p) => {
    // 早上（旭日东升：右手由胸下弧线升至肩前）+ 好（竖大拇指）
    if (p < 0.55) {
      const k = p / 0.55;
      return {
        left:  { pos: [0.10, -0.04, 0.28], hand: 'flat', palm: 'down', dir: 'inward', active: true },
        right: { pos: [-0.12, -0.04 + k * 0.22, 0.30], hand: 'open', palm: 'out', dir: 'up', active: true },
        expr:  { smile: 0.48 },
      };
    }
    return {
      head: [0.06 * Math.sin(((p - 0.55) / 0.45) * Math.PI), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.14, 0.12, 0.32], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
      expr: { smile: 0.58 },
    };
  },
  wanshanghao: (p) => {
    // 晚上（双手掌心向下交叠表示夜幕降临）+ 好（竖大拇指）
    if (p < 0.55) {
      const s = Math.sin((p / 0.55) * Math.PI);
      return {
        left:  { pos: [0.14 - s * 0.06, 0.08 - s * 0.06, 0.30], hand: 'flat', palm: 'down', dir: 'inward', active: true },
        right: { pos: [-0.14 + s * 0.06, 0.10 - s * 0.06, 0.32], hand: 'flat', palm: 'down', dir: 'inward', active: true },
        expr:  { smile: 0.40 },
      };
    }
    return {
      head: [0.06 * Math.sin(((p - 0.55) / 0.45) * Math.PI), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.14, 0.12, 0.32], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
      expr: { smile: 0.56 },
    };
  },
  xiexie: (p) => {
    // 国标《国家通用手语词典》「谢谢」：一手伸大拇指，关节向对方清晰弯曲两次 + 诚挚微笑点头
    const bend = Math.sin(p * Math.PI * 4) > 0;
    const dip = Math.sin(p * Math.PI * 4) * 0.025;
    return {
      head: [0.08 * Math.sin(p * Math.PI * 2), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.09, 0.09 - dip, 0.30 + dip * 0.7], hand: bend ? 'thankBent' : 'thumbUp', palm: 'inward', dir: 'upOut', active: true },
      expr: { smile: 0.58 },
    };
  },
  qing_invite: (p) => {
    // 国标「请」：右手五指并拢掌心朝上，由胸前优雅向外上方平伸相邀
    const s = Math.sin(p * Math.PI);
    return {
      head: [0.04 * s, 0, 0],
      left: IDLE_L,
      right: { pos: [-0.10 - s * 0.10, 0.02 + s * 0.04, 0.28 + s * 0.12], hand: 'flat', palm: 'up', dir: 'out', active: true },
      expr: { smile: 0.45 },
    };
  },
  qingwen: (p) => {
    // 国标「请问」：前半「请」（掌心向上前伸）+ 后半「问」（食指轻转配抬眉询问）
    if (p < 0.5) {
      const s = Math.sin((p / 0.5) * Math.PI);
      return {
        head: [0.03 * s, 0, 0],
        left: IDLE_L,
        right: { pos: [-0.10 - s * 0.08, 0.03, 0.28 + s * 0.10], hand: 'flat', palm: 'up', dir: 'out', active: true },
        expr: { smile: 0.36, browUp: 0.25 * s },
      };
    }
    const q = (p - 0.5) / 0.5;
    const a = q * Math.PI * 2;
    return {
      head: [-0.03, 0, 0.05],
      left: IDLE_L,
      right: { pos: [-0.14 + Math.cos(a) * 0.03, 0.11 + Math.sin(a) * 0.03, 0.32], hand: 'hook', palm: 'out', dir: 'up', active: true },
      expr: { smile: 0.24, browUp: 0.52 },
    };
  },
  duibuqi: (p) => {
    // 国标「对不起」：右手伸小指微摇（或掌心贴左胸轻揉）+ 微低头致歉
    const sw = Math.sin(p * Math.PI * 4) * 0.045;
    return {
      head: [0.11 * Math.sin(p * Math.PI), 0, 0.04],
      left: IDLE_L,
      right: { pos: [-0.06 + sw, 0.04, 0.26], hand: 'flat', palm: 'in', dir: 'inward', roll: sw * 2.0, active: true },
      expr: { smile: 0.05, browUp: 0.32 },
    };
  },
  meiwenti: (p) => {
    const nod = Math.sin(p * Math.PI * 2);
    return {
      head: [0.08 * Math.max(0, nod), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.14, 0.11, 0.30 + Math.sin(p * Math.PI) * 0.07], hand: 'ok', palm: 'out', dir: 'up', active: true },
      expr: { smile: 0.52 },
    };
  },
  zaijian: (p) => ({
    head: [0, 0, 0.04 * Math.sin(p * Math.PI * 2)],
    left: IDLE_L,
    right: { pos: [-0.24 + Math.sin(p * Math.PI * 6) * 0.06, 0.20, 0.28], hand: 'open', palm: 'out', dir: 'up', roll: Math.sin(p * Math.PI * 6) * 0.26, active: true },
    expr: { smile: 0.58 },
  }),
  huanying: (p) => {
    // 双手掌心朝上由外向胸前温暖相迎
    const w = Math.sin(p * Math.PI);
    return {
      left:  { pos: [0.28 - w * 0.14, 0.02 + w * 0.04, 0.35 - w * 0.08], hand: 'open', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.28 + w * 0.14, 0.02 + w * 0.04, 0.35 - w * 0.08], hand: 'open', palm: 'up', dir: 'out', active: true },
      expr:  { smile: 0.58 },
    };
  },
  gaoxing: (p) => {
    // 双手掌心向内在胸前轻快交替上抚
    const a = Math.sin(p * Math.PI * 4) * 0.05;
    return {
      left:  { pos: [0.12, 0.04 + a, 0.26], hand: 'open', palm: 'in', dir: 'inward', active: true },
      right: { pos: [-0.12, 0.04 - a, 0.26], hand: 'open', palm: 'in', dir: 'inward', active: true },
      expr:  { smile: 0.68 },
    };
  },
  xihuan: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.05, 0.06 - Math.sin(p * Math.PI) * 0.05, 0.25], hand: 'flat', palm: 'in', dir: 'inward', active: true },
    expr: { smile: 0.56 },
  }),
  ai: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.16, 0.14, 0.32 + Math.sin(p * Math.PI) * 0.06], hand: 'love', palm: 'out', dir: 'up', active: true },
    expr: { smile: 0.60 },
  }),
  pengyou: (p) => {
    // 双手食指钩合互扣
    const s = Math.sin(p * Math.PI * 2) * 0.035;
    return {
      allowTouch: true,
      left:  { pos: [0.05, 0.03 + s, 0.30], hand: 'hook', palm: 'in', dir: 'inward', active: true },
      right: { pos: [-0.05, 0.03 - s, 0.30], hand: 'hook', palm: 'out', dir: 'inward', active: true },
      expr:  { smile: 0.48 },
    };
  },
  renshi: (p) => {
    // 食指轻点太阳穴（知道）再指向对方
    if (p < 0.5) {
      return {
        left: IDLE_L,
        right: { pos: [-0.15, 0.24, 0.23], hand: 'point', palm: 'in', dir: 'up', active: true },
        expr: { smile: 0.36 },
      };
    }
    return {
      left: IDLE_L,
      right: { pos: [-0.10, 0.08, 0.36], hand: 'point', palm: 'inward', dir: 'out', active: true },
      expr: { smile: 0.48 },
    };
  },
  mingzi: (p) => {
    // 姓名/名字：右手食中指并拢轻点左胸牌位两下
    const tap = Math.sin(p * Math.PI * 4) * 0.025;
    return {
      left: IDLE_L,
      right: { pos: [0.03, 0.06, 0.25 + tap], hand: 'twoTight', palm: 'in', dir: 'inward', active: true },
      expr: { smile: 0.30 },
    };
  },

  // ---------- 2. 代词与人物称谓 ----------
  wo: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.04, 0.05, 0.26 - Math.sin(p * Math.PI) * 0.02], hand: 'point', palm: 'inward', dir: 'in', active: true },
    expr: { smile: 0.22 },
  }),
  ni: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.08, 0.07, 0.34 + Math.sin(p * Math.PI) * 0.08], hand: 'point', palm: 'inward', dir: 'out', active: true },
    expr: { smile: 0.26 },
  }),
  women: (p) => {
    const x = -0.18 + Math.sin(p * Math.PI) * 0.24;
    return {
      left: IDLE_L,
      right: { pos: [x, 0.07, 0.30], hand: 'point', palm: 'in', dir: 'in', active: true },
      expr: { smile: 0.34 },
    };
  },
  ta: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.26, 0.08, 0.34 + Math.sin(p * Math.PI) * 0.06], hand: 'point', palm: 'in', dir: 'outward', active: true },
    expr: { smile: 0.20 },
  }),
  baba: (p) => {
    // 国标「爸爸」：右手竖拇指在嘴角右侧轻点两下（传统/国标男长辈位置）
    const tap = Math.sin(p * Math.PI * 4) * 0.02;
    return {
      left: IDLE_L,
      right: { pos: [-0.14, 0.18 + tap, 0.24], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
      expr: { smile: 0.34 },
    };
  },
  mama: (p) => {
    // 国标「妈妈」：右手食指在右脸颊轻点两下配微笑
    const tap = Math.sin(p * Math.PI * 4) * 0.02;
    return {
      left: IDLE_L,
      right: { pos: [-0.14, 0.17 + tap, 0.23], hand: 'point', palm: 'in', dir: 'in', active: true },
      expr: { smile: 0.46 },
    };
  },
  jia: (p) => ({
    // 国标「家」：双手五指并拢指尖斜向上相抵，在胸前搭成屋顶三角形
    allowTouch: true,
    left:  { pos: [0.06, 0.14, 0.29], hand: 'flat', palm: 'inDown', dir: 'inUp', active: true },
    right: { pos: [-0.06, 0.14, 0.29], hand: 'flat', palm: 'inDown', dir: 'inUp', active: true },
    expr:  { smile: 0.38 },
  }),
  laoshi: (p) => {
    // 双手掌心相对自额前平稳向外轻展，寓意传道授业
    const s = Math.sin(p * Math.PI) * 0.08;
    return {
      left:  { pos: [0.14, 0.12, 0.28 + s], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.14, 0.12, 0.28 + s], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.36 },
    };
  },
  haizi: (p) => {
    const pat = Math.sin(p * Math.PI * 4) * 0.03;
    return {
      left: IDLE_L,
      right: { pos: [-0.18, -0.08 + pat, 0.30], hand: 'flat', palm: 'down', dir: 'out', active: true },
      expr: { smile: 0.38 },
    };
  },
  tingzhang: (p) => {
    // 听障/聋人：右手食指先近右耳再移至唇侧
    const y = p < 0.5 ? 0.21 : 0.15;
    const x = p < 0.5 ? -0.17 : -0.09;
    return {
      left: IDLE_L,
      right: { pos: [x, y, 0.23], hand: 'point', palm: 'in', dir: 'in', active: true },
      expr: { smile: 0.20 },
    };
  },

  // ---------- 3. 高频动词、判断与否定 ----------
  you: (p) => {
    const s = Math.sin(p * Math.PI);
    return {
      left: IDLE_L,
      right: { pos: [-0.08 - s * 0.08, 0.04, 0.26 + s * 0.08], hand: 'open', palm: 'up', dir: 'out', active: true },
      expr: { smile: 0.26 },
    };
  },
  meiyou: (p) => {
    const sw = Math.sin(p * Math.PI * 4) * 0.09;
    return {
      head: [0, Math.sin(p * Math.PI * 4) * 0.10, 0],
      left: IDLE_L,
      right: { pos: [-0.12 + sw, 0.07, 0.32], hand: 'flat', palm: 'out', dir: 'up', roll: sw * 2.2, active: true },
      expr: { smile: 0.04 },
    };
  },
  buyao: (p) => {
    const sw = Math.sin(p * Math.PI * 4) * 0.09;
    return {
      head: [0, Math.sin(p * Math.PI * 4) * 0.11, 0],
      left: IDLE_L,
      right: { pos: [-0.14 + sw, 0.08, 0.34], hand: 'open', palm: 'out', dir: 'up', roll: sw * 2.4, active: true },
      expr: { smile: 0.0, browDown: 0.24 },
    };
  },
  keyi: (p) => {
    const dip = Math.sin(p * Math.PI) * 0.07;
    return {
      head: [0.09 * Math.sin(p * Math.PI), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.14, 0.09 - dip, 0.32], hand: 'flat', palm: 'down', dir: 'out', active: true },
      expr: { smile: 0.44 },
    };
  },
  hao: (p) => ({
    head: [0.05 * Math.sin(p * Math.PI), 0, 0],
    left: IDLE_L,
    right: { pos: [-0.14, 0.11, 0.32 + Math.sin(p * Math.PI) * 0.05], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
    expr: { smile: 0.50 },
  }),
  zhidao: (p) => ({
    head: [0.08 * Math.sin(p * Math.PI), 0, 0],
    left: IDLE_L,
    right: { pos: [-0.16, 0.24, 0.23], hand: 'flat', palm: 'in', dir: 'up', active: true },
    expr: { smile: 0.36 },
  }),
  xuyao: (p) => {
    const pull = Math.sin(p * Math.PI) * 0.08;
    return {
      left: IDLE_L,
      right: { pos: [-0.12, 0.04, 0.34 - pull], hand: 'cup', palm: 'in', dir: 'inward', active: true },
      expr: { smile: 0.22 },
    };
  },
  shaodeng: (p) => {
    const tap = Math.sin(p * Math.PI * 4) * 0.04;
    return {
      left: IDLE_L,
      right: { pos: [-0.14, 0.03 - tap, 0.32], hand: 'open', palm: 'down', dir: 'out', active: true },
      expr: { smile: 0.26 },
    };
  },
  bangzhu: (p) => {
    // 国标「帮助」：左手竖拇指，右手平掌掌心向上托住左手下方一起向上轻托
    const lift = Math.sin(p * Math.PI) * 0.11;
    return {
      allowTouch: true,
      left:  { pos: [0.06, 0.00 + lift, 0.30], hand: 'thumbUp', palm: 'inward', dir: 'up', active: true },
      right: { pos: [-0.04, -0.07 + lift, 0.31], hand: 'flat', palm: 'up', dir: 'inward', active: true },
      expr:  { smile: 0.38, browUp: 0.18 },
    };
  },
  qu: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.10, 0.06, 0.26 + p * 0.16], hand: 'point', palm: 'down', dir: 'out', active: true },
    expr: { smile: 0.20 },
  }),
  lai: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.12, 0.08, 0.42 - p * 0.14], hand: 'hook', palm: 'in', dir: 'up', active: true },
    expr: { smile: 0.28 },
  }),
  zou: (p) => {
    const step = Math.sin(p * Math.PI * 4) * 0.05;
    return {
      left:  { pos: [0.10, -0.02 + Math.max(0, step), 0.30 + step], hand: 'flat', palm: 'down', dir: 'out', active: true },
      right: { pos: [-0.10, -0.02 + Math.max(0, -step), 0.30 - step], hand: 'flat', palm: 'down', dir: 'out', active: true },
      expr:  { smile: 0.22 },
    };
  },
  kan: (p) => ({
    // 国标「看」：右手 V 字食中指自眼侧向前平推
    left: IDLE_L,
    right: { pos: [-0.10, 0.20, 0.25 + Math.sin(p * Math.PI) * 0.13], hand: 'peace', palm: 'down', dir: 'out', active: true },
    expr: { smile: 0.22 },
  }),
  ting: (p) => ({
    // 国标「听」：右手半杯状置于右耳后方示意倾听
    head: [0, 0, -0.06],
    left: IDLE_L,
    right: { pos: [-0.18, 0.22, 0.22], hand: 'cup', palm: 'out', dir: 'up', active: true },
    expr: { smile: 0.24 },
  }),
  shuo: (p) => ({
    // 国标「说」：右手食指自唇前平稳向前轻移
    left: IDLE_L,
    right: { pos: [-0.05, 0.16, 0.24 + Math.sin(p * Math.PI) * 0.11], hand: 'point', palm: 'inward', dir: 'out', active: true },
    expr: { smile: 0.28 },
  }),
  xuexi: (p) => {
    // 国标「学习」：左手平掌朝上如书本，右手撮指从左掌升至额前（把知识收入脑海）
    const lift = Math.sin(p * Math.PI) * 0.20;
    return {
      left:  { pos: [0.11, -0.04, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.06, 0.02 + lift, 0.29 - lift * 0.25], hand: 'pinch5', palm: 'in', dir: 'up', active: true },
      expr:  { smile: 0.32 },
    };
  },
  kanshu: (p) => {
    // 国标「看书」：双手掌心向上并拢向外翻开如书页
    const open = Math.sin(p * Math.PI) * 0.08;
    return {
      left:  { pos: [0.08 + open, 0.00, 0.32], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.08 - open, 0.00, 0.32], hand: 'flat', palm: 'up', dir: 'out', active: true },
      expr:  { smile: 0.34 },
    };
  },
  gongzuo: (p) => {
    // 国标「工作」：双手握拳掌心向下，右手轻叩左手背两次
    const tap = Math.abs(Math.sin(p * Math.PI * 2)) * 0.06;
    return {
      allowTouch: true,
      left:  { pos: [0.06, -0.04, 0.30], hand: 'fist', palm: 'down', dir: 'inward', active: true },
      right: { pos: [-0.02, 0.02 + tap, 0.31], hand: 'fist', palm: 'down', dir: 'inward', active: true },
      expr:  { smile: 0.22 },
    };
  },
  kaihui: (p) => {
    // 国标「开会」：双手五指微曲由两侧向中间围合
    const c = Math.sin(p * Math.PI) * 0.11;
    return {
      left:  { pos: [0.22 - c, 0.03, 0.32], hand: 'cup', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.22 + c, 0.03, 0.32], hand: 'cup', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.24 },
    };
  },
  chifan: (p) => {
    // 国标「吃饭」：左手虚托碗，右手食中指似筷子往复送至嘴前两次
    const dip = Math.sin(p * Math.PI * 4) * 0.04;
    return {
      left:  { pos: [0.10, -0.04, 0.30], hand: 'cup', palm: 'up', dir: 'inward', active: true },
      right: { pos: [-0.06, 0.13 + dip, 0.26 - dip * 0.4], hand: 'twoTight', palm: 'in', dir: 'inward', active: true },
      expr:  { smile: 0.34 },
    };
  },
  heshui: (p) => {
    // 国标「喝水」：右手 C 形虚握水杯举至嘴前微微倾倒
    const tilt = Math.sin(p * Math.PI) * 0.42;
    return {
      head: [-0.05 * Math.sin(p * Math.PI), 0, 0],
      left: IDLE_L,
      right: { pos: [-0.08, 0.14 + Math.sin(p * Math.PI) * 0.04, 0.26], hand: 'cup', palm: 'inward', dir: 'out', roll: tilt, active: true },
      expr: { smile: 0.28 },
    };
  },
  mai: (p) => {
    // 买：右手捏钱递出
    const push = Math.sin(p * Math.PI) * 0.12;
    return {
      left:  { pos: [0.10, -0.04, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.06, 0.02, 0.28 + push], hand: 'pinch', palm: 'up', dir: 'out', active: true },
      expr:  { smile: 0.26 },
    };
  },
  zhifu: (p) => {
    // 扫码支付：左手平展似手机屏，右手食指轻扫屏幕
    const scan = Math.sin(p * Math.PI * 2) * 0.06;
    return {
      left:  { pos: [0.10, -0.02, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.04 + scan, 0.05, 0.31], hand: 'point', palm: 'down', dir: 'inward', active: true },
      expr:  { smile: 0.30 },
    };
  },
  dakai: (p) => {
    const o = Math.sin(p * Math.PI) * 0.16;
    return {
      left:  { pos: [0.08 + o, 0.04, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.08 - o, 0.04, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.28 },
    };
  },
  guanbi: (p) => {
    const c = Math.sin(p * Math.PI) * 0.14;
    return {
      left:  { pos: [0.22 - c, 0.04, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.22 + c, 0.04, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.20 },
    };
  },
  shouyu: (p) => {
    const a = p * Math.PI * 4;
    return {
      left:  { pos: [0.14 + Math.cos(a) * 0.04, 0.04 + Math.sin(a) * 0.04, 0.31], hand: 'open', palm: 'inward', dir: 'up', active: true },
      right: { pos: [-0.14 - Math.cos(a) * 0.04, 0.04 - Math.sin(a) * 0.04, 0.31], hand: 'open', palm: 'inward', dir: 'up', active: true },
      expr:  { smile: 0.42 },
    };
  },
  goutong: (p) => {
    const w = Math.sin(p * Math.PI * 4) * 0.07;
    return {
      left:  { pos: [0.10, 0.05, 0.30 + w], hand: 'point', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.10, 0.05, 0.30 - w], hand: 'point', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.40 },
    };
  },
  weixin: (p) => {
    const tap = Math.sin(p * Math.PI * 6) * 0.025;
    return {
      left:  { pos: [0.09, 0.00 + tap, 0.31], hand: 'thumbUp', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.09, 0.00 - tap, 0.31], hand: 'thumbUp', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.36 },
    };
  },
  zhongguo: (p) => {
    // 庄重在胸前竖划「中」字中轴线
    const drop = Math.sin(p * Math.PI) * 0.14;
    return {
      left:  { pos: [0.09, 0.04, 0.30], hand: 'cup', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.04, 0.14 - drop, 0.32], hand: 'point', palm: 'in', dir: 'down', active: true },
      expr:  { smile: 0.40 },
    };
  },
  yigong: (p) => {
    const c = Math.sin(p * Math.PI) * 0.10;
    return {
      left:  { pos: [0.22 - c, 0.03, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.22 + c, 0.03, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.24 },
    };
  },

  // ---------- 4. 疑问与时间 ----------
  nali: (p) => {
    // 国标「哪里/什么」：双手掌心向上在胸前左右轻摊摆动 + 抬眉疑问
    const sw = Math.sin(p * Math.PI * 4) * 0.05;
    return {
      head: [-0.03, sw * 0.6, 0.05],
      left:  { pos: [0.20 + sw, 0.03, 0.31], hand: 'open', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.20 - sw, 0.03, 0.31], hand: 'open', palm: 'up', dir: 'out', active: true },
      expr:  { smile: 0.10, browUp: 0.58 },
    };
  },
  duoshaoqian: (p) => {
    // 国标「多少钱」：前半拇食指轻捻（钱），后半摊掌抬眉（多少）
    const f = Math.sin(p * Math.PI * 4) * 0.025;
    return {
      head: [-0.02, 0, 0.04],
      left: IDLE_L,
      right: { pos: [-0.15, 0.09 + f, 0.32], hand: p < 0.55 ? 'pinch' : 'open', palm: 'up', dir: 'out', active: true },
      expr: { smile: 0.16, browUp: 0.48 },
    };
  },
  jintian: (p) => {
    // 国标「今天/现在」：双手掌心向下在胸前平稳轻按两次
    const dip = Math.sin(p * Math.PI * 4) * 0.035;
    return {
      left:  { pos: [0.14, 0.02 - dip, 0.31], hand: 'flat', palm: 'down', dir: 'out', active: true },
      right: { pos: [-0.14, 0.02 - dip, 0.31], hand: 'flat', palm: 'down', dir: 'out', active: true },
      expr:  { smile: 0.22 },
    };
  },
  mingtian: (p) => {
    // 国标「明天」：右手食指自右颊侧向前画弧摆出
    const a = p * Math.PI;
    return {
      left: IDLE_L,
      right: { pos: [-0.15, 0.16 + Math.sin(a) * 0.05, 0.24 + p * 0.15], hand: 'point', palm: 'inward', dir: 'out', active: true },
      expr: { smile: 0.28 },
    };
  },
  zuotian: (p) => {
    // 国标「昨天」：右手拇指自右颊侧向肩后轻指
    return {
      left: IDLE_L,
      right: { pos: [-0.18, 0.18, 0.27 - p * 0.05], hand: 'thumbUp', palm: 'inward', dir: 'in', active: true },
      expr: { smile: 0.20 },
    };
  },
  shijian: (p) => {
    // 国标「时间」：右手食指轻点左手腕表位两下
    const tap = Math.abs(Math.sin(p * Math.PI * 2)) * 0.04;
    return {
      allowTouch: true,
      left:  { pos: [0.09, -0.03, 0.30], hand: 'flat', palm: 'down', dir: 'inward', active: true },
      right: { pos: [0.01, 0.03 + tap, 0.31], hand: 'point', palm: 'down', dir: 'down', active: true },
      expr:  { smile: 0.22 },
    };
  },
  qing: (p) => {
    // 晴朗/明亮：双手由胸前握拢灿烂绽开
    const o = Math.sin(p * Math.PI);
    return {
      left:  { pos: [0.10 + o * 0.16, 0.10 + o * 0.08, 0.30], hand: o > 0.35 ? 'open' : 'pinch5', palm: 'out', dir: 'up', active: true },
      right: { pos: [-0.10 - o * 0.16, 0.10 + o * 0.08, 0.30], hand: o > 0.35 ? 'open' : 'pinch5', palm: 'out', dir: 'up', active: true },
      expr:  { smile: 0.52 },
    };
  },

  // ---------- 5. 交通出行与问路 ----------
  ditie: (p) => {
    // 国标「地铁」：左手掌心向下作地面，右手食中指在左手下方平稳前滑
    const glide = (p - 0.5) * 0.16;
    return {
      left:  { pos: [0.08, 0.06, 0.30], hand: 'flat', palm: 'down', dir: 'inward', active: true },
      right: { pos: [-0.04, -0.02, 0.30 + glide], hand: 'twoTight', palm: 'down', dir: 'out', active: true },
      expr:  { smile: 0.22 },
    };
  },
  gongjiao: (p) => {
    // 公交车：双手虚握方向盘在胸前左右轻转
    const steer = Math.sin(p * Math.PI * 2) * 0.05;
    return {
      left:  { pos: [0.14, 0.04 + steer, 0.33], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.14, 0.04 - steer, 0.33], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.22 },
    };
  },
  huoche: (p) => {
    // 火车：双手握拳在胸侧模拟火车车轮交替圆周转动
    const a = p * Math.PI * 4;
    return {
      left:  { pos: [0.16, 0.02 + Math.sin(a) * 0.05, 0.31 + Math.cos(a) * 0.05], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.16, 0.02 - Math.sin(a) * 0.05, 0.31 - Math.cos(a) * 0.05], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.22 },
    };
  },
  zhan: (p) => {
    // 国标「站」：左手掌心朝上，右手食中指竖立点落于左掌心
    const tap = Math.abs(Math.sin(p * Math.PI * 2)) * 0.045;
    return {
      allowTouch: true,
      left:  { pos: [0.08, -0.04, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.03, 0.05 + tap, 0.31], hand: 'peace', palm: 'in', dir: 'down', active: true },
      expr:  { smile: 0.20 },
    };
  },
  zuozhuan: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.08 + Math.sin(p * Math.PI) * 0.16, 0.07, 0.34], hand: 'point', palm: 'down', dir: 'left', active: true },
    expr: { smile: 0.20 },
  }),
  youzhuan: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.08 - Math.sin(p * Math.PI) * 0.18, 0.07, 0.34], hand: 'point', palm: 'down', dir: 'right', active: true },
    expr: { smile: 0.20 },
  }),

  // ---------- 6. 医院就医与健康 ----------
  yiyuan: (p) => {
    // 国标「医院」：左手微抬，右手食指清晰划红十字「十」
    const crossX = p < 0.5 ? 0 : (p - 0.5) * 0.12 - 0.06;
    const crossY = p < 0.5 ? (0.06 - p * 0.16) : -0.02;
    return {
      left:  { pos: [0.16, -0.03, 0.28], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [0.04 + crossX, 0.04 + crossY, 0.33], hand: 'point', palm: 'in', dir: 'inward', active: true },
      expr:  { smile: 0.14 },
    };
  },
  yisheng: (p) => {
    // 国标「医生」：左手掌心向上平放胸前，右手食中指并拢轻搭左手腕脉搏处把脉两下！
    const pulse = Math.sin(p * Math.PI * 4) * 0.02;
    return {
      allowTouch: true,
      left:  { pos: [0.10, -0.04, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [0.00, 0.02 + pulse, 0.31], hand: 'twoTight', palm: 'down', dir: 'inward', active: true },
      expr:  { smile: 0.18 },
    };
  },
  guahao: (p) => ({
    left:  { pos: [0.13, -0.05, 0.29], hand: 'flat', palm: 'up', dir: 'out', active: true },
    right: { pos: [-0.08, 0.04, 0.29 + Math.sin(p * Math.PI) * 0.10], hand: 'pinch', palm: 'down', dir: 'out', active: true },
    expr:  { smile: 0.20 },
  }),
  duzitong: (p) => {
    const press = Math.sin(p * Math.PI * 3) * 0.02;
    return {
      head: [0.06, 0, 0.04],
      left:  { pos: [0.09, -0.14, 0.26 + press], hand: 'cup', palm: 'in', dir: 'inward', active: true },
      right: { pos: [-0.09, -0.14, 0.26 + press], hand: 'cup', palm: 'in', dir: 'inward', active: true },
      expr:  { smile: 0.0, browDown: 0.58 },
    };
  },
  toutong: (p) => {
    // 国标「头痛」：右手食指在右太阳穴前微颤 + 皱眉
    const vib = Math.sin(p * Math.PI * 6) * 0.018;
    return {
      head: [0.04, 0, -0.05],
      left: IDLE_L,
      right: { pos: [-0.16 + vib, 0.23, 0.23], hand: 'point', palm: 'in', dir: 'inward', active: true },
      expr: { smile: 0.0, browDown: 0.62 },
    };
  },
  fashao: (p) => {
    // 国标「发烧」：右手手背贴近额头感温 + 微皱眉
    return {
      head: [0.04, 0, 0.03],
      left: IDLE_L,
      right: { pos: [-0.06, 0.24, 0.23], hand: 'flat', palm: 'out', dir: 'inward', active: true },
      expr: { smile: 0.0, browDown: 0.55 },
    };
  },
  yao: (p) => {
    // 国标「药」：左手掌心向上，右手拇指/撮指在左掌心画圈研磨药丸
    const a = p * Math.PI * 4;
    return {
      allowTouch: true,
      left:  { pos: [0.09, -0.04, 0.30], hand: 'flat', palm: 'up', dir: 'out', active: true },
      right: { pos: [0.02 + Math.cos(a) * 0.025, 0.02, 0.31 + Math.sin(a) * 0.025], hand: 'pinch', palm: 'down', dir: 'down', active: true },
      expr:  { smile: 0.16 },
    };
  },

  // ---------- 7. 餐饮点单与日常消费 ----------
  kafei: (p) => {
    // 国标「咖啡」：双手握拳上下叠置，右手在左手上方顺时针磨豆旋转两圈
    const a = p * Math.PI * 4;
    return {
      allowTouch: true,
      left:  { pos: [0.08, -0.04, 0.30], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.02 + Math.cos(a) * 0.04, 0.05, 0.31 + Math.sin(a) * 0.04], hand: 'fist', palm: 'down', dir: 'inward', active: true },
      expr:  { smile: 0.34 },
    };
  },
  cha: (p) => {
    // 茶：右手捏杯耳轻举至唇前轻品
    const lift = Math.sin(p * Math.PI) * 0.05;
    return {
      left: IDLE_L,
      right: { pos: [-0.08, 0.14 + lift, 0.27], hand: 'ok', palm: 'inward', dir: 'up', active: true },
      expr: { smile: 0.38 },
    };
  },
  shaobing: (p) => {
    // 少/少冰：双手掌心相对由宽向中间轻轻收拢
    const close = Math.sin(p * Math.PI) * 0.07;
    return {
      left:  { pos: [0.16 - close, 0.03, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.16 + close, 0.03, 0.31], hand: 'flat', palm: 'inward', dir: 'out', active: true },
      expr:  { smile: 0.26 },
    };
  },
  shouji: (p) => ({
    left: IDLE_L,
    right: { pos: [-0.17, 0.19, 0.24], hand: 'six', palm: 'inward', dir: 'up', active: true },
    expr: { smile: 0.30 },
  }),

  // ---------- 8. 活动二战斗元素国家通用手语招式 ----------
  fire: (p) => {
    const push = Math.sin(p * Math.PI);
    return {
      spine: [0.08 * push, 0, 0],
      left:  { pos: [0.15, 0.04 + push * 0.12, 0.30 + push * 0.18], hand: 'open', palm: 'out', dir: 'up', active: true },
      right: { pos: [-0.15, 0.06 + push * 0.12, 0.30 + push * 0.20], hand: 'open', palm: 'out', dir: 'up', active: true },
      expr:  { smile: 0.0, browDown: 0.50 },
    };
  },
  shield: (p) => {
    const g = Math.sin(p * Math.PI);
    return {
      left:  { pos: [0.12 + g * 0.08, 0.08, 0.32 + g * 0.10], hand: 'flat', palm: 'out', dir: 'up', active: true },
      right: { pos: [-0.12 - g * 0.08, 0.08, 0.32 + g * 0.10], hand: 'flat', palm: 'out', dir: 'up', active: true },
      expr:  { smile: 0.0, browDown: 0.32 },
    };
  },
  water: (p) => {
    const r = Math.sin(p * Math.PI * 3) * 0.06;
    return {
      left:  { pos: [0.16, 0.04 + r, 0.32], hand: 'open', palm: 'down', dir: 'out', active: true },
      right: { pos: [-0.16, 0.04 - r, 0.32], hand: 'open', palm: 'down', dir: 'out', active: true },
      expr:  { smile: 0.44 },
    };
  },
  wind: (p) => {
    const a = p * Math.PI * 2;
    return {
      left:  { pos: [0.18 + Math.cos(a) * 0.08, 0.06 + Math.sin(a) * 0.08, 0.34], hand: 'flat', palm: 'out', dir: 'upOut', active: true },
      right: { pos: [-0.18 - Math.cos(a) * 0.08, 0.06 - Math.sin(a) * 0.08, 0.34], hand: 'flat', palm: 'out', dir: 'upOut', active: true },
      expr:  { smile: 0.0, browDown: 0.36 },
    };
  },
  ice: (p) => ({
    left:  { pos: [0.14, 0.06, 0.34], hand: 'cup', palm: 'out', dir: 'up', active: true },
    right: { pos: [-0.14, 0.06, 0.34], hand: 'cup', palm: 'out', dir: 'up', active: true },
    expr:  { smile: 0.0, browDown: 0.42 },
  }),
  lightning: (p) => {
    const s = p < 0.45 ? (p / 0.45) : (1 - (p - 0.45) / 0.55);
    return {
      left:  { pos: [0.18, -0.04, 0.28], hand: 'fist', palm: 'inward', dir: 'out', active: true },
      right: { pos: [-0.14, 0.24 * s - 0.02 * (1 - s), 0.32 + (1 - s) * 0.16], hand: 'twoTight', palm: 'out', dir: s > 0.5 ? 'up' : 'downOut', active: true },
      expr:  { smile: 0.0, browDown: 0.58 },
    };
  },
  purify: (p) => CSL_IK_GENERATORS.qing(p),
  counter: (p) => {
    const press = Math.sin(p * Math.PI) * 0.08;
    return {
      left:  { pos: [0.16, 0.00 - press, 0.32], hand: 'flat', palm: 'down', dir: 'out', active: true },
      right: { pos: [-0.16, 0.00 - press, 0.32], hand: 'flat', palm: 'down', dir: 'out', active: true },
      expr:  { smile: 0.0, browDown: 0.35 },
    };
  },

  // ---------- 9. 中国国标单手/双手数字 0~10（精确掌心朝前展示） ----------
  num_0:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'letterO', palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_1:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'point',   palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_2:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'peace',   palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_3:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'threeCN', palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_4:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'four',    palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_5:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'open',    palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_6:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'six',     palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_7:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'pinch5',  palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_8:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'eight',   palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_9:  () => ({ left: IDLE_L, right: { pos: [-0.15, 0.12, 0.32], hand: 'hook',    palm: 'out', dir: 'up', active: true }, expr: { smile: 0.22 } }),
  num_10: () => ({
    // 国标数字「十」：双手食指胸前清晰交叉成「十」字
    allowTouch: true,
    left:  { pos: [0.05, 0.08, 0.30], hand: 'point', palm: 'in',  dir: 'inward', active: true },
    right: { pos: [-0.04, 0.08, 0.32], hand: 'point', palm: 'out', dir: 'up',     active: true },
    expr:  { smile: 0.22 },
  }),
};

/**
 * 传入任意手语词条对象（含 gloss / clip_id / pinyin_letters），输出国标精校 3D IK 姿态
 */
export function buildGlossPose(itemOrGloss, phase) {
  const p = THREE.MathUtils.clamp(phase, 0, 1);
  const obj = typeof itemOrGloss === 'string' ? { gloss: itemOrGloss } : (itemOrGloss || {});
  const clipKey = (obj.clip_id || '').replace(/^csl_/, '');

  // 1. 优先精确命中后端返回的 clip_id（覆盖全部国标手语词条）
  if (clipKey && CSL_IK_GENERATORS[clipKey]) {
    return CSL_IK_GENERATORS[clipKey](p);
  }

  // 2. 若是《汉语手指字母方案》拼音指拼序列（如 ['z','a','i']），按国标 26 字母精确手形与掌心朝向依次拼打！
  const letters = obj.pinyin_letters;
  if (Array.isArray(letters) && letters.length > 0) {
    const idx = Math.min(letters.length - 1, Math.floor(p * letters.length));
    const localP = (p * letters.length) - idx;
    const ch = String(letters[idx] || 'a').toLowerCase();
    const spec = PINYIN_LETTER_SPECS[ch] || { hand: 'open', palm: 'out', dir: 'up' };
    let dx = idx * 0.026;
    let dy = Math.sin(localP * Math.PI) * 0.035;
    if (spec.motion === 'j_arc') {
      dx += Math.sin(localP * Math.PI) * 0.04;
      dy = -Math.sin(localP * Math.PI) * 0.06;
    } else if (spec.motion === 'z_trace') {
      // 空中清晰划 Z 字三段轨迹
      if (localP < 0.33) { dx += (localP / 0.33) * 0.08 - 0.04; dy = 0.04; }
      else if (localP < 0.66) { const k = (localP - 0.33) / 0.33; dx += 0.04 - k * 0.08; dy = 0.04 - k * 0.08; }
      else { const k = (localP - 0.66) / 0.34; dx += -0.04 + k * 0.08; dy = -0.04; }
    }
    return {
      head: [0, 0, 0.02 * Math.sin(p * Math.PI * 2)],
      left: IDLE_L,
      right: { pos: [-0.18 + dx, 0.13 + dy, 0.32], hand: spec.hand, palm: spec.palm, dir: spec.dir, active: true },
      expr: { smile: 0.26 },
    };
  }

  // 3. 按中文关键词精确语义回落
  const g = (obj.gloss || '').trim();
  const alias = [
    ['nihao', ['你好', '您好']],
    ['zaoshanghao', ['早上好', '上午']],
    ['wanshanghao', ['晚上好', '下午']],
    ['qing_invite', ['请']],
    ['qingwen', ['请问', '问', '可以吗', '吗']],
    ['xiexie', ['谢谢', '感谢', '辛苦']],
    ['duibuqi', ['对不起', '抱歉']],
    ['meiwenti', ['没问题', '好的', '没关系', '不客气', '完成']],
    ['ditie', ['地铁']],
    ['gongjiao', ['公交']],
    ['huoche', ['火车']],
    ['zhan', ['站', '在', '这里']],
    ['nali', ['哪里', '什么', '怎么', '找']],
    ['yisheng', ['医生', '内科']],
    ['yiyuan', ['医院', '诊室']],
    ['toutong', ['头痛']],
    ['fashao', ['发烧']],
    ['yao', ['药']],
    ['duzitong', ['肚子痛', '痛', '不舒服']],
    ['kafei', ['咖啡', '拿铁', '美式']],
    ['cha', ['茶']],
    ['shaobing', ['少冰', '少糖', '少']],
    ['duoshaoqian', ['多少', '元', '钱']],
    ['zhifu', ['支付', '扫码']],
    ['bangzhu', ['帮', '助']],
    ['zaijian', ['再见', '拜']],
    ['buyao', ['不要', '不能', '不行', '不是']],
    ['meiyou', ['没有']],
    ['keyi', ['可以', '是']],
    ['fire', ['火', '焰']],
    ['shield', ['保护', '盾', '防']],
    ['water', ['水', '疗', '甘露']],
    ['lightning', ['雷', '电']],
    ['wind', ['风']],
  ];
  for (const [k, tokens] of alias) {
    if (tokens.some((tk) => g.includes(tk))) {
      return CSL_IK_GENERATORS[k](p);
    }
  }

  // 4. 兜底流畅胸前双臂手语演示（严格保持胸前 28cm 安全间距，永不穿模）
  const wave = Math.sin(p * Math.PI * 2);
  return {
    head: [0.03 * wave, 0, 0],
    left:  { pos: [0.16, 0.02 + wave * 0.04, 0.30], hand: 'open', palm: 'inward', dir: 'up', active: true },
    right: { pos: [-0.16, 0.06 - wave * 0.04, 0.32], hand: 'flat', palm: 'inward', dir: 'up', active: true },
    expr:  { smile: 0.26 },
  };
}

// ================= 活动二真实 3D 战斗结印与受击后仰姿态 =================
export function buildBattleActionPose(actionType, p) {
  const env = Math.sin(p * Math.PI);
  if (actionType === 'hit') {
    const hit = Math.sin(Math.min(1, p * 1.35) * Math.PI);
    return {
      spine: [-0.22 * hit, 0, 0],
      chest: [-0.16 * hit, 0, 0],
      head:  [-0.20 * hit, 0, 0.08 * hit],
      left:  { pos: [0.24, 0.06, 0.24 - hit * 0.06], hand: 'open', palm: 'out', dir: 'up', active: true },
      right: { pos: [-0.24, 0.06, 0.24 - hit * 0.06], hand: 'open', palm: 'out', dir: 'up', active: true },
      expr:  { smile: 0.0, browDown: 0.75 },
    };
  }
  if (actionType === 'shield' || actionType === 'ice') {
    return {
      spine: [-0.04 * env, 0, 0],
      left:  { pos: [0.14 + env * 0.06, 0.08, 0.36 + env * 0.14], hand: 'flat', palm: 'out', dir: 'up', active: true },
      right: { pos: [-0.14 - env * 0.06, 0.08, 0.36 + env * 0.14], hand: 'flat', palm: 'out', dir: 'up', active: true },
      expr:  { smile: 0.0, browDown: 0.35 },
    };
  }
  if (actionType === 'water' || actionType === 'heal') {
    return {
      spine: [-0.05 * env, 0, 0],
      left:  { pos: [0.18, 0.02 + env * 0.18, 0.32], hand: 'open', palm: 'up', dir: 'out', active: true },
      right: { pos: [-0.18, 0.02 + env * 0.18, 0.32], hand: 'open', palm: 'up', dir: 'out', active: true },
      expr:  { smile: 0.60 },
    };
  }
  const thrust = p < 0.32 ? (p / 0.32) * 0.3 : Math.sin(Math.min(1, (p - 0.32) / 0.68) * Math.PI);
  return {
    spine: [0.14 * thrust, 0, 0],
    chest: [0.08 * thrust, 0, 0],
    left:  { pos: [0.14, 0.06 + thrust * 0.06, 0.30 + thrust * 0.22], hand: 'open', palm: 'out', dir: 'up', active: true },
    right: { pos: [-0.12, 0.08 + thrust * 0.08, 0.32 + thrust * 0.26], hand: 'open', palm: 'out', dir: 'up', active: true },
    expr:  { smile: 0.0, browDown: 0.60 },
  };
}
