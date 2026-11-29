using System;
using System.Collections;
using Newtonsoft.Json;
using UnityEngine;

namespace ShengZhiXing.Battle
{
    [Serializable]
    public class BattleSkillEventPayload
    {
        public bool isPlayerActor;
        public string skillName;
        public string vfx; // fire | ice_shield | water_heal | wind_charge | ice_strike | lightning | earth_shield
        public int damageDealt;
        public int shieldGained;
        public int healed;
        public string hapticIntensity; // light | medium | heavy
    }

    /// <summary>
    /// 活动二 100 血 3D 石庭回合战斗导演：
    /// 负责双方 3D 角色出招动画、URP VFX Graph 粒子与地面动态火光反射、受击顿帧、镜头震动及回传手机线性马达震动事件。
    /// </summary>
    public class BattleStageDirector : MonoBehaviour
    {
        [Header("Fighters & Lights")]
        public Transform playerRoot;
        public Transform opponentRoot;
        public Light dynamicImpactLight;
        public Camera battleCamera;

        [Header("VFX Prefabs (URP VFX Graph / ParticleSystem)")]
        public GameObject fireArcVfx;
        public GameObject iceShieldVfx;
        public GameObject waterHealVfx;
        public GameObject windChargeVfx;
        public GameObject lightningStrikeVfx;

        public void SetupMatchJson(string json)
        {
            if (dynamicImpactLight != null) dynamicImpactLight.intensity = 0f;
            Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("BATTLE_STAGE_READY", new { ready = true });
        }

        public void PlaySkillEventJson(string json)
        {
            var evt = JsonConvert.DeserializeObject<BattleSkillEventPayload>(json);
            if (evt == null) return;
            StartCoroutine(ExecuteSkillRoutine(evt));
        }

        private IEnumerator ExecuteSkillRoutine(BattleSkillEventPayload evt)
        {
            Transform attacker = evt.isPlayerActor ? playerRoot : opponentRoot;
            Transform defender = evt.isPlayerActor ? opponentRoot : playerRoot;
            if (attacker == null || defender == null) yield break;

            Vector3 originPos = attacker.position;
            Vector3 lungeDir = (defender.position - attacker.position).normalized;

            // 1. 攻击型招式前冲蓄力
            if (evt.damageDealt > 0)
            {
                attacker.position = originPos + lungeDir * 0.45f;
            }

            // 2. 生成对应元素 URP 3D 特效与地面动态反射光
            SpawnVfx(evt.vfx, attacker.position + Vector3.up * 1.15f, defender.position + Vector3.up * 1.15f);
            StartCoroutine(PulseDynamicFloorLight(evt.vfx));

            yield return new WaitForSeconds(0.28f);

            // 3. 命中反馈：击中顿帧 + 镜头微震 + 触发手机原生线性马达震动（听障核心体感！）
            if (evt.damageDealt > 0)
            {
                Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("TRIGGER_HAPTIC", new { intensity = evt.hapticIntensity });
                StartCoroutine(CameraShakeRoutine(evt.damageDealt >= 20 ? 0.14f : 0.08f, 0.22f));
            }

            yield return new WaitForSeconds(0.25f);
            attacker.position = originPos;
            Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("BATTLE_ANIM_DONE", new { skill = evt.skillName });
        }

        private void SpawnVfx(string vfxType, Vector3 fromPos, Vector3 toPos)
        {
            GameObject prefab = vfxType switch
            {
                "ice_shield" or "earth_shield" => iceShieldVfx,
                "water_heal" => waterHealVfx,
                "wind_charge" => windChargeVfx,
                "lightning" => lightningStrikeVfx,
                _ => fireArcVfx
            };
            if (prefab == null) return;

            bool selfCast = vfxType is "ice_shield" or "earth_shield" or "water_heal" or "wind_charge";
            Vector3 spawnAt = selfCast ? fromPos : Vector3.Lerp(fromPos, toPos, 0.55f);
            var instance = Instantiate(prefab, spawnAt, Quaternion.LookRotation((toPos - fromPos).normalized));
            Destroy(instance, 2.0f);
        }

        private IEnumerator PulseDynamicFloorLight(string vfxType)
        {
            if (dynamicImpactLight == null) yield break;
            dynamicImpactLight.color = vfxType switch
            {
                "ice_shield" or "ice_strike" => new Color(0.45f, 0.80f, 1.0f),
                "water_heal" => new Color(0.22f, 0.78f, 0.62f),
                "lightning" => new Color(0.85f, 0.88f, 1.0f),
                _ => new Color(1.0f, 0.54f, 0.18f)
            };

            float elapsed = 0f;
            while (elapsed < 0.55f)
            {
                elapsed += Time.deltaTime;
                dynamicImpactLight.intensity = Mathf.Sin((elapsed / 0.55f) * Mathf.PI) * 3.8f;
                yield return null;
            }
            dynamicImpactLight.intensity = 0f;
        }

        private IEnumerator CameraShakeRoutine(float magnitude, float duration)
        {
            if (battleCamera == null) yield break;
            Vector3 startPos = battleCamera.transform.localPosition;
            float elapsed = 0f;
            while (elapsed < duration)
            {
                elapsed += Time.deltaTime;
                battleCamera.transform.localPosition = startPos + UnityEngine.Random.insideUnitSphere * magnitude;
                yield return null;
            }
            battleCamera.transform.localPosition = startPos;
        }
    }
}
