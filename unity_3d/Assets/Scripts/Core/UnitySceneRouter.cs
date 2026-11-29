using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace ShengZhiXing.Core
{
    public enum App3DMode
    {
        SignStudioMode,    // 同屏全双工生活沟通：柔和棚拍光 + 30fps 智能省电
        LearnOrbitMode,    // 学习实验室：360° 自由拖转观察手指遮挡
        DialogueLiveMode,  // 活动一：AI 纯手语情境房间
        BattleArenaMode    // 活动二：100 血 3D 写实石庭战斗舞台 (60fps)
    }

    /// <summary>
    /// 单实例常驻四模式调度器：
    /// 彻底避免多 Unity 实例 OOM 闪退与冷启动黑屏，并自动按手机 GPU 档位分级调控 URP 画质。
    /// </summary>
    public class UnitySceneRouter : MonoBehaviour
    {
        [Header("Mode Roots")]
        public GameObject studioRoot;
        public GameObject dialogueEnvironmentRoot;
        public GameObject battleArenaRoot;

        [Header("Cameras")]
        public Camera main3DCamera;
        public Transform studioCameraAnchor;
        public Transform learnOrbitPivot;
        public Transform battleCameraAnchor;

        public App3DMode CurrentMode { get; private set; } = App3DMode.SignStudioMode;

        private void Start()
        {
            AutoDetectDeviceTier();
            SwitchMode("SignStudioMode");
        }

        public void AutoDetectDeviceTier()
        {
            int memMB = SystemInfo.systemMemorySize;
            int vramMB = SystemInfo.graphicsMemorySize;
            if (memMB >= 7500 && vramMB >= 2000)
                ApplyQualityTier("high");
            else if (memMB >= 4000)
                ApplyQualityTier("medium");
            else
                ApplyQualityTier("low");
        }

        public void ApplyQualityTier(string tier)
        {
            switch ((tier ?? "medium").ToLowerInvariant())
            {
                case "high":
                    QualitySettings.SetQualityLevel(Mathf.Min(2, QualitySettings.names.Length - 1), true);
                    break;
                case "low":
                    QualitySettings.SetQualityLevel(0, true);
                    break;
                default:
                    QualitySettings.SetQualityLevel(Mathf.Min(1, QualitySettings.names.Length - 1), true);
                    break;
            }
        }

        public void SwitchMode(string modeName)
        {
            if (!Enum.TryParse(modeName, true, out App3DMode nextMode))
                nextMode = App3DMode.SignStudioMode;

            CurrentMode = nextMode;

            bool isBattle = nextMode == App3DMode.BattleArenaMode;
            bool isDialogue = nextMode == App3DMode.DialogueLiveMode;

            if (studioRoot != null) studioRoot.SetActive(!isBattle);
            if (dialogueEnvironmentRoot != null) dialogueEnvironmentRoot.SetActive(isDialogue);
            if (battleArenaRoot != null) battleArenaRoot.SetActive(isBattle);

            // 沟通模式限 30fps 控温省电，战斗模式开启 60fps 保证打击流畅度
            Application.targetFrameRate = isBattle ? 60 : 30;

            if (main3DCamera != null)
            {
                Transform anchor = isBattle ? battleCameraAnchor : studioCameraAnchor;
                if (anchor != null)
                {
                    main3DCamera.transform.SetPositionAndRotation(anchor.position, anchor.rotation);
                }
            }

            // 切场景强制回收未引用贴图/网格，保障中端手机稳定低内存
            Resources.UnloadUnusedAssets();
            Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("MODE_READY", new { mode = nextMode.ToString() });
        }
    }
}
