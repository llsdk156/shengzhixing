/**
 * 「声之形」V2 60fps 真实时 WebGL 3D 骨骼与影院级特效渲染主引擎
 * - 默认加载中国真人写实 PBR 模型（cn_real_female.glb / cn_real_male.glb），兼容可选 VRM；
 * - 沟通与学习页采用纯白无干扰画布 + 上半身特写画框，确保脸部微表情与十指骨骼无比清晰；
 * - 解析二连杆 IK + 防穿模安全包络，实时广播 GLOSS_STEP_ACTIVE 同步高亮下方文字与学习词条；
 * - 活动二采用超清中国现代都市黄金时刻天台全景背景 + 影院级火球/青玉穹顶盾/紫霄神雷/风刃/甘露特效。
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

import {
  UnifiedHumanoidRig,
  buildBattleActionPose,
  buildBattleIdlePose,
  buildGlossPose,
  buildIdlePose,
} from './csl_motion_library.js';
import { BattleVfxManager } from './battle_vfx_3d.js';

const PRESET_MODELS = {
  linqing:        './models/linqing.vrm',
  suqing:         './models/suqing.vrm',
  guyan:          './models/guyan.vrm',
};

function resolvePresetUrl(rawUrl, fallbackKey = 'linqing') {
  if (!rawUrl) return PRESET_MODELS[fallbackKey] || PRESET_MODELS.linqing;
  if (rawUrl.startsWith('data:') || rawUrl.startsWith('blob:') || rawUrl.startsWith('http://') || rawUrl.startsWith('https://')) {
    return rawUrl;
  }
  const low = rawUrl.toLowerCase();
  if (low.includes('suqing')) return PRESET_MODELS.suqing;
  if (low.includes('guyan')) return PRESET_MODELS.guyan;
  if (low.includes('linqing')) return PRESET_MODELS.linqing;
  return PRESET_MODELS[fallbackKey] || PRESET_MODELS.linqing;
}

const params = new URLSearchParams(window.location.search);
let currentMode = params.get('mode') || 'SignStudioMode';
const initialAvatarKey = params.get('avatar') || 'linqing';
const initialGloss = params.get('gloss') || (currentMode === 'SignStudioMode' ? '你好' : '');

const loadingEl = document.getElementById('loading-pill');
const loadingTextEl = document.getElementById('loading-text');
const angleBadgeEl = document.getElementById('angle-badge');
const combatBannerEl = document.getElementById('combat-banner');

function setLoadingText(msg) {
  if (loadingTextEl) loadingTextEl.textContent = msg;
}

// ================= 1. Renderer & Scene 初始化 =================
const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: false,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.getElementById('canvas-host').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xfaf9f6); // 沟通与学习页默认极净暖白空白背景

const camera = new THREE.PerspectiveCamera(28, window.innerWidth / window.innerHeight, 0.08, 120);
camera.position.set(0, 1.40, 1.18);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
controls.minDistance = 0.85;
controls.maxDistance = 2.6;
controls.minPolarAngle = Math.PI * 0.25;
controls.maxPolarAngle = Math.PI * 0.68;
controls.target.set(0, 1.32, 0);
controls.enabled = currentMode === 'LearnOrbitMode';

// 影视级柔和三点打光（针对中国真人肤质优化，干净立体无油光）
const hemiLight = new THREE.HemisphereLight(0xffffff, 0xd8d4cc, 0.92);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfff8f0, 1.32);
keyLight.position.set(2.0, 3.2, 2.8);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.bias = -0.0005;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xe4effc, 0.52);
fillLight.position.set(-2.5, 1.8, 2.0);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xfff0da, 0.56);
rimLight.position.set(0.2, 2.4, -2.8);
scene.add(rimLight);

// ================= 2. 场景构建（沟通/学习纯白背景 vs 活动二高清中国现代都市天台） =================
const studioGroup = new THREE.Group();
const battleGroup = new THREE.Group();
scene.add(studioGroup);
scene.add(battleGroup);

// 沟通 & 学习：完全保持纯白无杂物空白背景（仅出现真人上半身！）

// 活动二：AAA 云端镜面天台 · 暮色流金演武广场（完美融合背景 A 陆家嘴/深圳湾超级天际线与流金灯带）
function createBasaltSlateDeckTexture() {
  const sz = 512;
  const c = document.createElement('canvas');
  c.width = sz;
  c.height = sz;
  const ctx = c.getContext('2d');
  // 湿润深玄武岩石板主底色，与背景 A 云端镜面天台石材色调无缝衔接
  const grad = ctx.createLinearGradient(0, 0, sz, sz);
  grad.addColorStop(0, '#323842');
  grad.addColorStop(0.5, '#2b313b');
  grad.addColorStop(1, '#363c46');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, sz, sz);
  for (let i = 0; i < 2800; i++) {
    const x = Math.random() * sz;
    const y = Math.random() * sz;
    const r = 0.7 + Math.random() * 1.8;
    ctx.fillStyle = i % 3 === 0 ? 'rgba(255,212,146,0.06)' : (i % 2 === 0 ? 'rgba(18,22,28,0.20)' : 'rgba(140,165,195,0.07)');
    ctx.fillRect(x, y, r, r);
  }
  // 现代大板暗缝石砖拼缝
  ctx.strokeStyle = 'rgba(14,17,22,0.72)';
  ctx.lineWidth = 3;
  for (let k = 0; k <= sz; k += 128) {
    ctx.beginPath(); ctx.moveTo(k, 0); ctx.lineTo(k, sz); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, k); ctx.lineTo(sz, k); ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(9, 5);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildModernChineseBattleArena() {
  // 1. 湿润镜面微反光深色玄武岩石板主舞台
  const deckMat = new THREE.MeshStandardMaterial({
    map: createBasaltSlateDeckTexture(),
    roughness: 0.24,
    metalness: 0.32,
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(24, 9.5), deckMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.z = 0.85;
  floor.receiveShadow = true;
  battleGroup.add(floor);

  // 2. 背景 A 同款两侧低阶梯看台 + 嵌入式暖金建筑 LED 流金灯带
  const darkSlateMat = new THREE.MeshStandardMaterial({ color: 0x222730, roughness: 0.30, metalness: 0.45 });
  const warmGoldLedMat = new THREE.MeshBasicMaterial({ color: 0xffd27d });

  // 主台后缘无边水景石槛 + 贯穿暖金灯带
  const curb = new THREE.Mesh(new THREE.BoxGeometry(16.4, 0.09, 0.22), darkSlateMat);
  curb.position.set(0, 0.045, -2.05);
  battleGroup.add(curb);

  const rearLed = new THREE.Mesh(new THREE.BoxGeometry(15.8, 0.022, 0.035), warmGoldLedMat);
  rearLed.position.set(0, 0.092, -1.94);
  battleGroup.add(rearLed);

  // 两侧建筑阶梯光带，引导视线聚焦两位中国真人手语对决主角
  for (const side of [-1, 1]) {
    const stepBase = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.14, 4.8), darkSlateMat);
    stepBase.position.set(side * 4.15, 0.07, 0.15);
    battleGroup.add(stepBase);

    const stepLed = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.022, 4.75), warmGoldLedMat);
    stepLed.position.set(side * 2.56, 0.135, 0.15);
    battleGroup.add(stepLed);

    const stepLed2 = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.018, 4.75), warmGoldLedMat);
    stepLed2.position.set(side * 2.74, 0.055, 0.15);
    battleGroup.add(stepLed2);
  }

  // 3. 后方镜面无边水池带（反射暮色蓝天与金色云隙光，绝不遮挡超级城市天际线！）
  const mirrorWaterMat = new THREE.MeshStandardMaterial({
    color: 0x1a2b40,
    roughness: 0.05,
    metalness: 0.88,
  });
  const waterStrip = new THREE.Mesh(new THREE.PlaneGeometry(24, 3.2), mirrorWaterMat);
  waterStrip.rotation.x = -Math.PI / 2;
  waterStrip.position.set(0, 0.02, -3.75);
  battleGroup.add(waterStrip);

  // 4. 极简透明玻璃边栏（仅置左右两侧，正中开阔直视陆家嘴/深圳湾流金天际线）
  const steelMat = new THREE.MeshStandardMaterial({ color: 0x181c22, roughness: 0.30, metalness: 0.85 });
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0xbcd8f2,
    transparent: true,
    opacity: 0.18,
    roughness: 0.06,
    metalness: 0.08,
  });
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(3.8, 0.032, 0.05), steelMat);
    rail.position.set(side * 4.4, 0.90, -2.10);
    battleGroup.add(rail);
    const glass = new THREE.Mesh(new THREE.BoxGeometry(3.75, 0.80, 0.018), glassMat);
    glass.position.set(side * 4.4, 0.48, -2.10);
    battleGroup.add(glass);
  }

  // 5. 超清背景 A「云端镜面天台 · 暮色流金」全景天际线
  const texLoader = new THREE.TextureLoader();
  const skylineTex = texLoader.load('./textures/cn_modern_rooftop_bg.jpg');
  skylineTex.colorSpace = THREE.SRGBColorSpace;
  const backdropMat = new THREE.MeshBasicMaterial({ map: skylineTex });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(25.2, 14.2), backdropMat);
  backdrop.position.set(0, 2.72, -10.5);
  battleGroup.add(backdrop);
}

buildModernChineseBattleArena();
const vfxManager = new BattleVfxManager(battleGroup);

// ================= 3. 双格式（中国真人 GLB + 可选 VRM）统一加载器 =================
const loader = new GLTFLoader();
loader.register((parser) => new VRMLoaderPlugin(parser));

const state = {
  studioEntity: null,   // { root, vrm, rig }
  playerEntity: null,
  opponentEntity: null,
  playbackSpeed: 1.0,
  glossQueue: initialGloss ? [{ gloss: initialGloss, duration_sec: 1.35 }] : [],
  lastFullQueue: initialGloss ? [{ gloss: initialGloss, duration_sec: 1.35 }] : [],
  activeGlossIndex: 0,
  lastBroadcastIndex: -1,
  glossPhase: 0,
  loopPlayback: currentMode === 'LearnOrbitMode' || currentMode === 'DialogueLiveMode',
  blinkTimer: 2.6,
  playerAction: null,
  opponentAction: null,
  shakeIntensity: 0,
  cameraBasePos: new THREE.Vector3(0, 1.32, 3.88),
  cameraBaseLook: new THREE.Vector3(0, 1.02, 0),
};

function normalizeEntityHeight(root, targetHeight) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const h = Math.max(0.2, box.max.y - box.min.y);
  const scale = targetHeight / h;
  root.scale.setScalar(scale);
  root.updateMatrixWorld(true);
  const box2 = new THREE.Box3().setFromObject(root);
  root.position.y -= box2.min.y;
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;
    }
  });
}

async function loadCharacterEntity(url, targetHeight = 1.66, onProgress = null) {
  const gltf = await loader.loadAsync(url, (ev) => {
    if (onProgress && ev && ev.total > 0) {
      onProgress(Math.min(1, ev.loaded / ev.total));
    }
  });
  const vrm = gltf.userData.vrm || null;
  const root = vrm ? vrm.scene : gltf.scene;
  if (vrm) {
    VRMUtils.removeUnnecessaryVertices(root);
    VRMUtils.combineSkeletons(root);
    if (vrm.meta?.metaVersion === '0') {
      VRMUtils.rotateVRM0(vrm);
    }
  }
  normalizeEntityHeight(root, targetHeight);
  const rig = new UnifiedHumanoidRig(root, vrm);
  // 首帧立即施加自然垂臂姿态，避免 T-pose 闪烁
  rig.applyBodyPose(buildIdlePose(0), 1.0, 60.0);
  if (vrm) vrm.update(0.016);
  return { root, vrm, rig };
}

function disposeEntity(entity, parent) {
  if (!entity) return;
  parent.remove(entity.root);
  if (entity.vrm) {
    VRMUtils.deepDispose(entity.root);
  }
}

/**
 * 沟通 & 学习：标准上半身手语播报员特写构图（头顶安全留白 ~10%，底部裁至腰腹上方，脸与双手最大化清晰展示！）
 */
function frameUpperBodyStudioCamera(entity) {
  if (!entity) return;
  const headY = entity.rig.headY || 1.50;
  // 头顶安全留白 ~12%，双肩、双肘与胸前十指全部完整落在纯白画布内，绝不裁切肘部
  const targetY = headY - 0.18;
  const dist = currentMode === 'LearnOrbitMode' ? 1.44 : 1.38;
  camera.fov = 30;
  camera.updateProjectionMatrix();
  camera.position.set(currentMode === 'LearnOrbitMode' ? 0.30 : 0.0, targetY + 0.05, dist);
  controls.target.set(0, targetY, 0);
  controls.update();
}

async function loadStudioAvatar(urlOrKey) {
  if (loadingEl) loadingEl.style.display = 'flex';
  try {
    const url = resolvePresetUrl(urlOrKey, initialAvatarKey);
    const entity = await loadCharacterEntity(url, 1.66);
    disposeEntity(state.studioEntity, studioGroup);
    state.studioEntity = entity;
    studioGroup.add(entity.root);
    entity.root.position.set(0, entity.root.position.y, 0);
    // VRM0 经 rotateVRM0 后 Math.PI 朝向 +Z；GLB（Avaturn/AvatarSDK）默认 0 即正面朝向 +Z！
    entity.root.rotation.y = entity.vrm ? Math.PI : 0;
    frameUpperBodyStudioCamera(entity);
    window.parent?.postMessage({ type: 'UNITY_EVENT', event: 'AVATAR_READY', mode: currentMode }, '*');
  } catch (err) {
    console.error('[ThreeStage] Load studio avatar failed:', err);
  } finally {
    if (loadingEl) loadingEl.style.display = 'none';
  }
}

async function loadBattleFighters(playerUrlOrKey = 'linqing', oppUrlOrKey = 'guyan') {
  if (loadingEl) loadingEl.style.display = 'flex';
  setLoadingText('正在载入 3D 角色（首次加载后本地缓存秒开）0%');
  let pProg = 0;
  let oProg = 0;
  const updateCombined = () => {
    const pct = Math.min(99, Math.round(((pProg + oProg) * 0.5) * 100));
    setLoadingText(`正在载入 3D 角色（加载后缓存秒开）${pct}%`);
  };
  try {
    const pUrl = resolvePresetUrl(playerUrlOrKey, 'linqing');
    const oUrl = resolvePresetUrl(oppUrlOrKey, 'guyan');

    // 先加载玩家并立即登台，同时并行加载对手（告别漫长黑屏干等！）
    const pPromise = loadCharacterEntity(pUrl, 1.66, (r) => { pProg = r; updateCombined(); }).then((pEnt) => {
      disposeEntity(state.playerEntity, battleGroup);
      state.playerEntity = pEnt;
      pEnt.root.position.x = -1.24;
      pEnt.root.rotation.y = pEnt.vrm ? -Math.PI * 0.58 : Math.PI * 0.42;
      pEnt.rig.applyBodyPose(buildBattleIdlePose(0, true), 1.0, 60.0);
      battleGroup.add(pEnt.root);
      return pEnt;
    });

    const oPromise = loadCharacterEntity(oUrl, 1.74, (r) => { oProg = r; updateCombined(); }).then((oEnt) => {
      disposeEntity(state.opponentEntity, battleGroup);
      state.opponentEntity = oEnt;
      oEnt.root.position.x = 1.24;
      oEnt.root.rotation.y = oEnt.vrm ? Math.PI * 0.58 : -Math.PI * 0.42;
      oEnt.rig.applyBodyPose(buildBattleIdlePose(0, false), 1.0, 60.0);
      battleGroup.add(oEnt.root);
      return oEnt;
    });

    await Promise.all([pPromise, oPromise]);
    window.parent?.postMessage({ type: 'UNITY_EVENT', event: 'BATTLE_READY' }, '*');
  } catch (err) {
    console.error('[ThreeStage] Load battle fighters failed:', err);
  } finally {
    if (loadingEl) loadingEl.style.display = 'none';
  }
}

function applySceneMode(mode) {
  currentMode = mode;
  const isBattle = mode === 'BattleArenaMode';
  studioGroup.visible = !isBattle;
  battleGroup.visible = isBattle;
  controls.enabled = mode === 'LearnOrbitMode';
  state.loopPlayback = mode === 'LearnOrbitMode' || mode === 'DialogueLiveMode';

  if (angleBadgeEl) {
    angleBadgeEl.style.display = mode === 'LearnOrbitMode' ? 'block' : 'none';
  }

  if (isBattle) {
    scene.background = new THREE.Color(0x162235);
    scene.fog = null;
    // 背景 A 暮色流金影院级冷暖对撞打光：右侧暖金云隙轮廓光 + 正面通透柔和补光，人物与米白/深松石新中式服饰立体高级
    hemiLight.color.setHex(0x9bc0e8);
    hemiLight.groundColor.setHex(0x3a3228);
    hemiLight.intensity = 1.15;
    keyLight.color.setHex(0xffdfa8);
    keyLight.intensity = 1.62;
    fillLight.color.setHex(0xcbe2ff);
    fillLight.intensity = 0.92;
    rimLight.color.setHex(0xffc978);
    rimLight.intensity = 0.95;
    camera.fov = 34;
    camera.updateProjectionMatrix();
    state.cameraBasePos.set(0, 1.28, 3.88);
    state.cameraBaseLook.set(0, 0.98, 0);
    camera.position.copy(state.cameraBasePos);
    camera.lookAt(state.cameraBaseLook);
    if (!state.playerEntity || !state.opponentEntity) {
      loadBattleFighters();
    }
  } else {
    // 沟通 & 学习：纯粹极净空白暖白背景 + 高质感影棚柔光
    scene.background = new THREE.Color(0xfaf9f6);
    scene.fog = null;
    hemiLight.color.setHex(0xffffff);
    hemiLight.groundColor.setHex(0xd8d4cc);
    hemiLight.intensity = 0.96;
    keyLight.color.setHex(0xfff9f2);
    keyLight.intensity = 1.28;
    fillLight.color.setHex(0xe8f1fc);
    fillLight.intensity = 0.58;
    rimLight.color.setHex(0xfff3e0);
    rimLight.intensity = 0.48;
    if (!state.studioEntity) {
      loadStudioAvatar(initialAvatarKey);
    } else {
      frameUpperBodyStudioCamera(state.studioEntity);
    }
  }
}

let bannerTimer = null;
function showCombatBanner(text, colorHex) {
  if (!combatBannerEl) return;
  combatBannerEl.textContent = text;
  combatBannerEl.style.borderColor = colorHex;
  combatBannerEl.style.color = colorHex;
  combatBannerEl.classList.add('visible');
  clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => combatBannerEl.classList.remove('visible'), 1450);
}

function triggerBattleSkill(payload) {
  const isPlayer = payload.isPlayerActor !== false;
  const vfx = payload.vfx || 'fire';
  const vfxRecipe = payload.vfxRecipe || payload.vfx_recipe || null;
  const skillName = payload.skillName || '手势绝技';
  const dmg = Number(payload.damageDealt || 0);
  const shield = Number(payload.shieldGained || 0);
  const heal = Number(payload.healed || 0);

  const casterPos = new THREE.Vector3(isPlayer ? -1.16 : 1.16, 0, 0);
  const targetPos = new THREE.Vector3(isPlayer ? 1.16 : -1.16, 0, 0);

  if (isPlayer) state.playerAction = { type: vfx, age: 0, duration: 0.92 };
  else state.opponentAction = { type: vfx, age: 0, duration: 0.92 };

  const tagPrefix = vfxRecipe?.element_tag ? `[${vfxRecipe.element_tag}] ` : '';
  let badgeText = `${tagPrefix}${skillName}`;
  let badgeColor = vfxRecipe?.primary_color || '#1F6E5C';
  if (dmg > 0) {
    badgeText = `${tagPrefix}${skillName}  -${dmg} HP`;
    if (!vfxRecipe?.primary_color) badgeColor = '#B4342C';
  } else if (shield > 0) {
    badgeText = `${tagPrefix}${skillName}  护盾 +${shield}`;
    if (!vfxRecipe?.primary_color) badgeColor = '#155345';
  } else if (heal > 0) {
    badgeText = `${tagPrefix}${skillName}  生命 +${heal}`;
    if (!vfxRecipe?.primary_color) badgeColor = '#1F6E5C';
  }
  showCombatBanner(badgeText, badgeColor);

  const shakePow = Number(vfxRecipe?.camera_shake || 0.11);
  vfxManager.spawn(vfx, casterPos, targetPos, () => {
    if (dmg > 0) {
      state.shakeIntensity = Math.max(0.08, shakePow);
      if (isPlayer) state.opponentAction = { type: 'hit', age: 0, duration: 0.65 };
      else state.playerAction = { type: 'hit', age: 0, duration: 0.65 };
    }
  }, vfxRecipe);
}

// ================= 4. Flutter <-> 3D 引擎强类型双向消息 =================
window.addEventListener('message', (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;
  const action = msg.action;
  let payload = msg.payload;
  if (typeof payload === 'string' && (payload.startsWith('{') || payload.startsWith('['))) {
    try { payload = JSON.parse(payload); } catch (_) {}
  }

  switch (action) {
    case 'SWITCH_MODE':
      applySceneMode(typeof payload === 'string' ? payload : payload?.mode || 'SignStudioMode');
      break;
    case 'LOAD_AVATAR_GLB': {
      const slot = payload?.slot || 'signer';
      const url = payload?.glbUrl || payload?.url;
      if (slot === 'battle_player') {
        loadBattleFighters(url, undefined);
      } else {
        loadStudioAvatar(url);
      }
      break;
    }
    case 'PLAY_GLOSS_QUEUE': {
      const seq = payload?.gloss_sequence || [];
      if (Array.isArray(seq) && seq.length > 0) {
        const normalized = seq.map((item) => (typeof item === 'string'
          ? { gloss: item, duration_sec: 1.2 }
          : {
              gloss: item.gloss || '',
              clip_id: item.clip_id || '',
              pinyin_letters: item.pinyin_letters || [],
              duration_sec: Number(item.duration_sec || 1.2),
            }));
        state.glossQueue = normalized;
        state.lastFullQueue = normalized;
        state.activeGlossIndex = 0;
        state.lastBroadcastIndex = -1;
        state.glossPhase = 0;
        if (typeof payload?.loop === 'boolean') {
          state.loopPlayback = payload.loop;
        }
      }
      break;
    }
    case 'REPLAY_LAST': {
      if (state.lastFullQueue.length > 0) {
        state.glossQueue = [...state.lastFullQueue];
        state.activeGlossIndex = 0;
        state.lastBroadcastIndex = -1;
        state.glossPhase = 0;
      }
      break;
    }
    case 'SET_PLAYBACK_SPEED': {
      const sp = parseFloat(payload);
      if (!Number.isNaN(sp) && sp >= 0.25 && sp <= 2.5) state.playbackSpeed = sp;
      break;
    }
    case 'BATTLE_CAST_SKILL':
      triggerBattleSkill(payload || {});
      break;
    default:
      break;
  }
});

renderer.domElement.addEventListener('dblclick', () => {
  if (currentMode === 'LearnOrbitMode' && state.studioEntity) {
    frameUpperBodyStudioCamera(state.studioEntity);
  }
});

// ================= 5. 60fps 实时动画与微表情循环 =================
let lastTime = performance.now();
let elapsed = 0;
let pageVisible = true;
document.addEventListener('visibilitychange', () => {
  pageVisible = !document.hidden;
  lastTime = performance.now();
});

function updateBlink(entity, dt, expr) {
  state.blinkTimer -= dt;
  if (state.blinkTimer <= 0) state.blinkTimer = 2.8 + Math.random() * 3.2;
  const blink = state.blinkTimer < 0.16 ? Math.sin((state.blinkTimer / 0.16) * Math.PI) : 0;
  entity.rig.setExpressions({
    blink,
    smile: expr?.smile ?? 0.22,
    browUp: expr?.browUp ?? 0,
    browDown: expr?.browDown ?? 0,
  });
}

function animate(now) {
  requestAnimationFrame(animate);
  if (!pageVisible) return;

  const dt = Math.min((now - lastTime) / 1000, 0.05);
  lastTime = now;
  elapsed += dt;

  if (currentMode === 'BattleArenaMode') {
    for (const [ent, isP] of [[state.playerEntity, true], [state.opponentEntity, false]]) {
      if (!ent) continue;
      const act = isP ? state.playerAction : state.opponentAction;
      let pose;
      if (act) {
        act.age += dt;
        const p = Math.min(1, act.age / act.duration);
        pose = buildBattleActionPose(act.type, p);
        if (act.age >= act.duration) {
          if (isP) state.playerAction = null;
          else state.opponentAction = null;
        }
      } else {
        pose = buildBattleIdlePose(elapsed, isP);
      }
      ent.rig.applyBodyPose(pose, dt, 13.0);
      updateBlink(ent, dt, pose.expr);
      if (ent.vrm) ent.vrm.update(dt);
    }

    vfxManager.update(dt);

    const swayX = Math.sin(elapsed * 0.5) * 0.05;
    let sx = 0, sy = 0;
    if (state.shakeIntensity > 0.001) {
      sx = (Math.random() - 0.5) * state.shakeIntensity * 2.2;
      sy = (Math.random() - 0.5) * state.shakeIntensity * 1.5;
      state.shakeIntensity *= Math.exp(-8.5 * dt);
    }
    camera.position.set(state.cameraBasePos.x + swayX + sx, state.cameraBasePos.y + sy, state.cameraBasePos.z);
    camera.lookAt(state.cameraBaseLook);
  } else if (state.studioEntity) {
    let pose;
    if (state.glossQueue.length > 0) {
      const item = state.glossQueue[state.activeGlossIndex] || state.glossQueue[0];
      if (state.activeGlossIndex !== state.lastBroadcastIndex) {
        state.lastBroadcastIndex = state.activeGlossIndex;
        window.parent?.postMessage({
          type: 'UNITY_EVENT',
          event: 'GLOSS_STEP_ACTIVE',
          mode: currentMode,
          index: state.activeGlossIndex,
          gloss: item.gloss,
        }, '*');
      }
      const dur = Math.max(0.75, item.duration_sec || 1.2);
      state.glossPhase += (dt * state.playbackSpeed) / dur;

      if (state.glossPhase >= 1.0) {
        if (state.activeGlossIndex + 1 < state.glossQueue.length) {
          state.activeGlossIndex += 1;
          state.glossPhase = 0;
        } else if (state.loopPlayback) {
          state.activeGlossIndex = 0;
          state.lastBroadcastIndex = -1;
          state.glossPhase = 0;
        } else {
          state.glossQueue = [];
          state.glossPhase = 0;
          window.parent?.postMessage({
            type: 'UNITY_EVENT',
            event: 'GLOSS_QUEUE_DONE',
            mode: currentMode,
          }, '*');
        }
      }
      pose = buildGlossPose(item, Math.min(1, state.glossPhase));
    } else {
      pose = buildIdlePose(elapsed);
    }

    state.studioEntity.rig.applyBodyPose(pose, dt, 10.5 * Math.max(0.65, state.playbackSpeed));
    updateBlink(state.studioEntity, dt, pose.expr);
    if (state.studioEntity.vrm) state.studioEntity.vrm.update(dt);

    if (controls.enabled) {
      controls.update();
      if (angleBadgeEl) {
        const az = Math.round(((THREE.MathUtils.radToDeg(controls.getAzimuthalAngle()) % 360) + 360) % 360);
        angleBadgeEl.textContent = `360° 自由观察 · ${az}°`;
      }
    }
  }

  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

applySceneMode(currentMode);
requestAnimationFrame(animate);
window.parent?.postMessage({ type: 'UNITY_EVENT', event: 'ENGINE_BOOTED', mode: currentMode }, '*');
