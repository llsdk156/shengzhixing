using System;
using Newtonsoft.Json;
using UnityEngine;

namespace ShengZhiXing.Bridge
{
    [Serializable]
    public class FlutterCommand
    {
        public string action;
        public string payload;
    }

    [Serializable]
    public class UnityOutboundEvent
    {
        public string eventType;
        public string payload;
    }

    /// <summary>
    /// 接收 Flutter (flutter_embed_unity) 发来的强类型 JSON 指令，并安全转发至 3D 场景路由、手语动画与战斗导演。
    /// </summary>
    public class FlutterBridgeReceiver : MonoBehaviour
    {
        public static FlutterBridgeReceiver Instance { get; private set; }

        [Header("Scene Controllers")]
        public Core.UnitySceneRouter sceneRouter;
        public Avatar.AvaturnHumanoidBinder avatarBinder;
        public SignLanguage.SignAnimatorController signAnimator;
        public Battle.BattleStageDirector battleDirector;

        private void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Destroy(gameObject);
                return;
            }
            Instance = this;
            DontDestroyOnLoad(gameObject);
        }

        /// <summary>
        /// 由 Flutter 通过 EmbedUnity.sendToUnity("FlutterBridgeReceiver", "OnFlutterMessage", json) 调用。
        /// </summary>
        public void OnFlutterMessage(string rawJson)
        {
            if (string.IsNullOrWhiteSpace(rawJson)) return;
            try
            {
                var cmd = JsonConvert.DeserializeObject<FlutterCommand>(rawJson);
                if (cmd == null || string.IsNullOrEmpty(cmd.action)) return;

                switch (cmd.action)
                {
                    case "SWITCH_MODE":
                        sceneRouter?.SwitchMode(cmd.payload);
                        break;
                    case "LOAD_AVATAR_GLB":
                        avatarBinder?.LoadAvatarFromJson(cmd.payload);
                        break;
                    case "PLAY_GLOSS_QUEUE":
                        signAnimator?.EnqueueGlossJson(cmd.payload);
                        break;
                    case "SET_PLAYBACK_SPEED":
                        if (float.TryParse(cmd.payload, out float spd))
                            signAnimator?.SetPlaybackSpeed(spd);
                        break;
                    case "ORBIT_CAMERA":
                        if (float.TryParse(cmd.payload, out float deltaX))
                            signAnimator?.OrbitCameraHorizontal(deltaX);
                        break;
                    case "BATTLE_SETUP":
                        battleDirector?.SetupMatchJson(cmd.payload);
                        break;
                    case "BATTLE_CAST_SKILL":
                        battleDirector?.PlaySkillEventJson(cmd.payload);
                        break;
                    case "SET_QUALITY_TIER":
                        sceneRouter?.ApplyQualityTier(cmd.payload);
                        break;
                    default:
                        Debug.LogWarning($"[FlutterBridge] Unknown action: {cmd.action}");
                        break;
                }
            }
            catch (Exception ex)
            {
                Debug.LogError($"[FlutterBridge] Parse error: {ex.Message}");
                EmitToFlutter("UNITY_ERROR", ex.Message);
            }
        }

        public void EmitToFlutter(string eventType, object payloadObj)
        {
            var envelope = new UnityOutboundEvent
            {
                eventType = eventType,
                payload = payloadObj is string s ? s : JsonConvert.SerializeObject(payloadObj)
            };
            string json = JsonConvert.SerializeObject(envelope);

            // 当项目在 Unity Editor 中接入 flutter_embed_unity 插件后，取消下行注释即可直连原生回调：
            // FlutterEmbedUnity.SendToFlutter(json);
            Debug.Log($"[Unity -> Flutter] {json}");
        }
    }
}
