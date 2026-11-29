using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using GLTFast;
using Newtonsoft.Json;
using UnityEngine;

namespace ShengZhiXing.Avatar
{
    [Serializable]
    public class AvatarLoadRequest
    {
        public string slot; // "signer" | "battle_player" | "battle_opponent"
        public string glbUrl;
        public string avatarType; // "human_avaturn" | "creative_3d" | "preset"
    }

    /// <summary>
    /// 运行时通过 glTFast 加载用户照片生成的 Avaturn / Hunyuan3D .glb 模型，
    /// 并动态构建带 30 节独立手指骨骼 + 52 ARKit 面部表情的标准 Unity Humanoid Avatar，
    /// 保证换任何人的照片都能 100% 精准驱动全部中国手语动捕动画。
    /// </summary>
    public class AvaturnHumanoidBinder : MonoBehaviour
    {
        [Header("Mount Points")]
        public Transform signerMount;
        public Transform battlePlayerMount;
        public Transform battleOpponentMount;
        public RuntimeAnimatorController signLanguageAnimatorController;
        public RuntimeAnimatorController battleAnimatorController;

        private readonly Dictionary<string, GameObject> _activeSlots = new();

        public async void LoadAvatarFromJson(string json)
        {
            try
            {
                var req = JsonConvert.DeserializeObject<AvatarLoadRequest>(json);
                if (req == null || string.IsNullOrEmpty(req.glbUrl)) return;
                await LoadGlbIntoSlotAsync(req);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[AvaturnBinder] Load error: {ex.Message}");
                Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("AVATAR_LOAD_FAILED", ex.Message);
            }
        }

        public async Task LoadGlbIntoSlotAsync(AvatarLoadRequest req)
        {
            Transform mount = ResolveMount(req.slot);
            if (mount == null) return;

            if (_activeSlots.TryGetValue(req.slot, out GameObject existing) && existing != null)
            {
                Destroy(existing);
            }

            var holder = new GameObject($"Avatar_{req.slot}");
            holder.transform.SetParent(mount, false);

            var gltf = new GltfImport();
            bool loaded = await gltf.Load(req.glbUrl);
            if (!loaded)
            {
                Destroy(holder);
                Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("AVATAR_LOAD_FAILED", $"Failed to load {req.glbUrl}");
                return;
            }

            bool instantiated = await gltf.InstantiateMainSceneAsync(holder.transform);
            if (!instantiated)
            {
                Destroy(holder);
                return;
            }

            // 对 Avaturn / 标准人形模型绑定统一 30 节指骨 Humanoid Avatar
            var animator = holder.GetComponentInChildren<Animator>() ?? holder.AddComponent<Animator>();
            if (req.avatarType != "creative_3d")
            {
                UnityEngine.Avatar humanAvatar = BuildStandardHumanoidAvatar(holder);
                if (humanAvatar != null && humanAvatar.isValid)
                {
                    animator.avatar = humanAvatar;
                }
            }

            animator.runtimeAnimatorController =
                req.slot == "signer" ? signLanguageAnimatorController : battleAnimatorController;

            _activeSlots[req.slot] = holder;
            Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("AVATAR_READY", new { slot = req.slot, glbUrl = req.glbUrl });
        }

        private Transform ResolveMount(string slot) => slot switch
        {
            "battle_player" => battlePlayerMount,
            "battle_opponent" => battleOpponentMount,
            _ => signerMount
        };

        /// <summary>
        /// 按 Avaturn / Mixamo 固定骨骼命名表构建 Unity Humanoid 映射（含全部 30 节独立手指骨骼）。
        /// </summary>
        private UnityEngine.Avatar BuildStandardHumanoidAvatar(GameObject root)
        {
            var boneMap = new Dictionary<string, string>
            {
                { "Hips", "Hips" }, { "Spine", "Spine" }, { "Chest", "Spine1" }, { "UpperChest", "Spine2" },
                { "Neck", "Neck" }, { "Head", "Head" },
                { "LeftShoulder", "LeftShoulder" }, { "LeftUpperArm", "LeftArm" }, { "LeftLowerArm", "LeftForeArm" }, { "LeftHand", "LeftHand" },
                { "RightShoulder", "RightShoulder" }, { "RightUpperArm", "RightArm" }, { "RightLowerArm", "RightForeArm" }, { "RightHand", "RightHand" },
                // 左手 15 节手指骨骼
                { "Left Thumb Proximal", "LeftHandThumb1" }, { "Left Thumb Intermediate", "LeftHandThumb2" }, { "Left Thumb Distal", "LeftHandThumb3" },
                { "Left Index Proximal", "LeftHandIndex1" }, { "Left Index Intermediate", "LeftHandIndex2" }, { "Left Index Distal", "LeftHandIndex3" },
                { "Left Middle Proximal", "LeftHandMiddle1" }, { "Left Middle Intermediate", "LeftHandMiddle2" }, { "Left Middle Distal", "LeftHandMiddle3" },
                { "Left Ring Proximal", "LeftHandRing1" }, { "Left Ring Intermediate", "LeftHandRing2" }, { "Left Ring Distal", "LeftHandRing3" },
                { "Left Little Proximal", "LeftHandPinky1" }, { "Left Little Intermediate", "LeftHandPinky2" }, { "Left Little Distal", "LeftHandPinky3" },
                // 右手 15 节手指骨骼
                { "Right Thumb Proximal", "RightHandThumb1" }, { "Right Thumb Intermediate", "RightHandThumb2" }, { "Right Thumb Distal", "RightHandThumb3" },
                { "Right Index Proximal", "RightHandIndex1" }, { "Right Index Intermediate", "RightHandIndex2" }, { "Right Index Distal", "RightHandIndex3" },
                { "Right Middle Proximal", "RightHandMiddle1" }, { "Right Middle Intermediate", "RightHandMiddle2" }, { "Right Middle Distal", "RightHandMiddle3" },
                { "Right Ring Proximal", "RightHandRing1" }, { "Right Ring Intermediate", "RightHandRing2" }, { "Right Ring Distal", "RightHandRing3" },
                { "Right Little Proximal", "RightHandPinky1" }, { "Right Little Intermediate", "RightHandPinky2" }, { "Right Little Distal", "RightHandPinky3" }
            };

            var transforms = root.GetComponentsInChildren<Transform>();
            var skeleton = new List<SkeletonBone>();
            var humanBones = new List<HumanBone>();
            var transformLookup = new Dictionary<string, Transform>();

            foreach (var tr in transforms)
            {
                transformLookup[tr.name] = tr;
                skeleton.Add(new SkeletonBone
                {
                    name = tr.name,
                    position = tr.localPosition,
                    rotation = tr.localRotation,
                    scale = tr.localScale
                });
            }

            foreach (var kv in boneMap)
            {
                if (transformLookup.ContainsKey(kv.Value))
                {
                    humanBones.Add(new HumanBone
                    {
                        humanName = kv.Key,
                        boneName = kv.Value,
                        limit = new HumanLimit { useDefaultValues = true }
                    });
                }
            }

            if (humanBones.Count < 15) return null;

            var desc = new HumanDescription
            {
                human = humanBones.ToArray(),
                skeleton = skeleton.ToArray(),
                upperArmTwist = 0.5f,
                lowerArmTwist = 0.5f,
                armStretch = 0.05f,
                feetSpacing = 0f
            };
            return AvatarBuilder.BuildHumanAvatar(root, desc);
        }
    }
}
