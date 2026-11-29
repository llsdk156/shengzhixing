#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

namespace ShengZhiXing.EditorTools
{
    /// <summary>
    /// 一键构建「声之形」中国现代风格 URP 写实 3D 主场景并调用本机 RTX 5060 GPU 渲染实机画面：
    /// - 人物材质微调为自然东方黑发与温润现代穿搭（真实 Avaturn / AvatarSDK 扫描级骨骼人像，零简笔画）；
    /// - 战斗舞台采用「中国现代建筑天台/新中式都市演武场」风格（浅灰水磨石地砖、深炭钢构与暖木格栅栏杆、远处现代都市天际线晨雾）；
    /// - 粒子特效绑定 128x128 柔边高斯光斑贴图（彻底消除方块粒子），配合 URP ACES 电影色调映射与动态地光反射。
    /// </summary>
    public static class ShengZhiXingSceneSetup
    {
        private const string ScenePath = "Assets/Scenes/MainUnifiedScene.unity";
        private const string SignerGlbPath = "Assets/Avatars/SignerDefault.glb";
        private const string OpponentGlbPath = "Assets/Avatars/BattleOpponent.glb";

        [MenuItem("ShengZhiXing/1. Build Modern-Chinese URP Scene & Render Previews")]
        public static void BuildAndRenderRealPreviews()
        {
            BuildUnifiedScene();
            RenderRealGpuPreviews();
        }

        public static void BuildUnifiedScene()
        {
            EnsureFolder("Assets/Settings");
            EnsureFolder("Assets/Materials");
            EnsureFolder("Assets/Textures");
            EnsureFolder("Assets/Prefabs/VFX");
            EnsureFolder("Assets/Scenes");

            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

            var urpAsset = EnsureUrpAsset();
            GraphicsSettings.defaultRenderPipeline = urpAsset;
            QualitySettings.renderPipeline = urpAsset;

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // 现代摄影棚克制三色环境光
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.54f, 0.54f, 0.53f);
            RenderSettings.ambientEquatorColor = new Color(0.45f, 0.44f, 0.43f);
            RenderSettings.ambientGroundColor = new Color(0.28f, 0.27f, 0.26f);

            CreateGlobalPostProcessVolume();

            var camGo = new GameObject("Main3DCamera");
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.86f, 0.85f, 0.83f);
            cam.fieldOfView = 27f;
            cam.nearClipPlane = 0.05f;
            cam.farClipPlane = 80f;
            cam.allowHDR = true;
            var uac = camGo.AddComponent<UniversalAdditionalCameraData>();
            uac.renderPostProcessing = true;
            uac.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;
            camGo.tag = "MainCamera";

            // ================= 1. 中国现代极简摄影棚（生活同屏沟通 + 学习 360°） =================
            var studioRoot = new GameObject("StudioRoot");
            CreateDirectionalLight("KeyLight_WarmStudio", studioRoot.transform, new Vector3(24f, -26f, 0f), new Color(1.0f, 0.96f, 0.92f), 0.92f);
            CreateDirectionalLight("FillLight_CoolSoft", studioRoot.transform, new Vector3(14f, 130f, 0f), new Color(0.86f, 0.92f, 0.99f), 0.36f);
            CreateDirectionalLight("RimLight_HairEdge", studioRoot.transform, new Vector3(20f, 174f, 0f), new Color(1.0f, 0.96f, 0.90f), 0.46f);

            // 现代暖白微肌理墙面背景 + 极简木格栅侧饰（中国现代室内设计感）
            var wallMat = CreateUrpLitMaterial("Assets/Materials/ModernStudioWall.mat", new Color(0.80f, 0.79f, 0.76f), 0.05f, 0.0f);
            var woodMat = CreateUrpLitMaterial("Assets/Materials/ModernTeakWood.mat", new Color(0.44f, 0.32f, 0.22f), 0.24f, 0.02f);

            var studioBackdrop = GameObject.CreatePrimitive(PrimitiveType.Quad);
            studioBackdrop.name = "ModernStudioWall";
            studioBackdrop.transform.SetParent(studioRoot.transform, false);
            studioBackdrop.transform.position = new Vector3(0f, 1.40f, -1.25f);
            studioBackdrop.transform.rotation = Quaternion.Euler(0f, 180f, 0f);
            studioBackdrop.transform.localScale = new Vector3(6.5f, 4.2f, 1f);
            studioBackdrop.GetComponent<MeshRenderer>().sharedMaterial = wallMat;

            // 右侧几根克制的现代原木装饰竖条（柔焦虚化背景氛围，绝不抢人物主体）
            for (int i = 0; i < 5; i++)
            {
                var slat = GameObject.CreatePrimitive(PrimitiveType.Cube);
                slat.name = $"WoodSlat_{i}";
                slat.transform.SetParent(studioRoot.transform, false);
                slat.transform.position = new Vector3(0.78f + i * 0.11f, 1.45f, -1.18f);
                slat.transform.localScale = new Vector3(0.032f, 2.8f, 0.03f);
                slat.GetComponent<MeshRenderer>().sharedMaterial = woodMat;
            }

            var orbitPivot = new GameObject("LearnOrbitPivot");
            orbitPivot.transform.SetParent(studioRoot.transform, false);
            orbitPivot.transform.position = new Vector3(0f, 1.32f, 0f);

            var signerMount = new GameObject("SignerAvatarMount");
            signerMount.transform.SetParent(orbitPivot.transform, false);
            signerMount.transform.localPosition = new Vector3(0f, -1.32f, 0f);

            var signerInstance = InstantiateNormalizedGlb(SignerGlbPath, signerMount.transform, 1.70f, 0f);
            if (signerInstance != null)
            {
                ApplyModernEastAsianMaterialStyle(signerInstance, "StudioSigner", isFemaleSigner: true);
                PoseSignerNaturally(signerInstance);
            }

            // 构图留出头顶安全呼吸余量，胸肩与双手完整居中
            var studioCamAnchor = new GameObject("StudioCameraAnchor");
            studioCamAnchor.transform.SetParent(studioRoot.transform, false);
            studioCamAnchor.transform.position = new Vector3(0f, 1.48f, 1.66f);
            studioCamAnchor.transform.LookAt(new Vector3(0f, 1.38f, 0f));

            // ================= 2. 活动一情境环境 =================
            var dialogueRoot = new GameObject("DialogueEnvironmentRoot");
            dialogueRoot.SetActive(false);

            // ================= 3. 活动二：中国现代都市天台演武广场（100 血 3D 对战） =================
            var battleRoot = new GameObject("BattleArenaRoot");
            CreateDirectionalLight("ModernSunsetKey", battleRoot.transform, new Vector3(30f, -38f, 0f), new Color(1.0f, 0.94f, 0.88f), 0.74f);
            CreateDirectionalLight("ModernSkyFill", battleRoot.transform, new Vector3(18f, 145f, 0f), new Color(0.80f, 0.88f, 0.96f), 0.32f);

            // 现代浅灰水磨石拼接广场地面
            var plazaTex = GenerateModernTerrazzoTexture("Assets/Textures/ModernPlazaFloor.png");
            var plazaMat = CreateUrpLitMaterial("Assets/Materials/ModernPlazaFloor.mat", new Color(0.76f, 0.76f, 0.75f), 0.48f, 0.08f, plazaTex, new Vector2(6f, 5f));
            var darkSteelMat = CreateUrpLitMaterial("Assets/Materials/ModernCharcoalSteel.mat", new Color(0.18f, 0.19f, 0.21f), 0.55f, 0.65f);
            var glassRailMat = CreateTranslucentGlassMaterial("Assets/Materials/ModernGlassRail.mat", new Color(0.78f, 0.88f, 0.92f, 0.24f));

            var plazaFloor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            plazaFloor.name = "ModernPlazaFloor";
            plazaFloor.transform.SetParent(battleRoot.transform, false);
            plazaFloor.transform.localScale = new Vector3(3.4f, 1f, 2.5f);
            plazaFloor.GetComponent<MeshRenderer>().sharedMaterial = plazaMat;

            // 现代玻璃幕墙护栏 + 深炭金属立柱 + 暖光建筑地脚灯条
            for (int i = -4; i <= 4; i++)
            {
                var post = GameObject.CreatePrimitive(PrimitiveType.Cube);
                post.name = $"SteelPost_{i + 5}";
                post.transform.SetParent(battleRoot.transform, false);
                post.transform.position = new Vector3(i * 1.55f, 0.52f, 3.2f);
                post.transform.localScale = new Vector3(0.08f, 1.04f, 0.08f);
                post.GetComponent<MeshRenderer>().sharedMaterial = darkSteelMat;
            }
            var topHandrail = GameObject.CreatePrimitive(PrimitiveType.Cube);
            topHandrail.name = "ModernHandrail";
            topHandrail.transform.SetParent(battleRoot.transform, false);
            topHandrail.transform.position = new Vector3(0f, 1.04f, 3.2f);
            topHandrail.transform.localScale = new Vector3(13.6f, 0.05f, 0.09f);
            topHandrail.GetComponent<MeshRenderer>().sharedMaterial = darkSteelMat;

            var glassPanel = GameObject.CreatePrimitive(PrimitiveType.Cube);
            glassPanel.name = "ModernGlassPanel";
            glassPanel.transform.SetParent(battleRoot.transform, false);
            glassPanel.transform.position = new Vector3(0f, 0.52f, 3.2f);
            glassPanel.transform.localScale = new Vector3(13.2f, 0.92f, 0.02f);
            glassPanel.GetComponent<MeshRenderer>().sharedMaterial = glassRailMat;

            // 远景中国现代都市天际线天幕（上海/深圳/杭州式现代高层建筑剪影 + 温柔晴雾天空）
            var cityTex = GenerateModernChineseSkylineTexture("Assets/Textures/ModernChineseCitySky.png");
            var skyWallMat = CreateUrpUnlitTextureMaterial("Assets/Materials/ModernCityBackdrop.mat", cityTex);
            var skyWall = GameObject.CreatePrimitive(PrimitiveType.Quad);
            skyWall.name = "ModernCitySkylineBackdrop";
            skyWall.transform.SetParent(battleRoot.transform, false);
            skyWall.transform.position = new Vector3(0f, 3.0f, 10.5f);
            skyWall.transform.localScale = new Vector3(22f, 9.6f, 1f);
            skyWall.GetComponent<MeshRenderer>().sharedMaterial = skyWallMat;

            // 双方中国现代风格写实 3D 战士
            var playerMount = new GameObject("BattlePlayerMount");
            playerMount.transform.SetParent(battleRoot.transform, false);
            playerMount.transform.position = new Vector3(-1.32f, 0f, 0f);
            var playerFighter = InstantiateNormalizedGlb(SignerGlbPath, playerMount.transform, 1.70f, 84f);
            if (playerFighter != null)
            {
                ApplyModernEastAsianMaterialStyle(playerFighter, "BattlePlayer", isFemaleSigner: true);
                PoseBattleCastForward(playerFighter, true);
            }

            var oppMount = new GameObject("BattleOpponentMount");
            oppMount.transform.SetParent(battleRoot.transform, false);
            oppMount.transform.position = new Vector3(1.32f, 0f, 0f);
            var oppFighter = InstantiateNormalizedGlb(OpponentGlbPath, oppMount.transform, 1.74f, -84f);
            if (oppFighter != null)
            {
                ApplyModernEastAsianMaterialStyle(oppFighter, "BattleOpponent", isFemaleSigner: false);
                PoseBattleCastForward(oppFighter, false);
            }

            // 柔边高斯粒子贴图 + 5 套 3D 元素特效预制体（零方块！）
            var softGlowTex = GenerateSoftRadialParticleTexture("Assets/Textures/SoftRadialGlow.png");
            var fireVfx = CreateFlameArcVfxPrefab("Assets/Prefabs/VFX/FireArcVFX.prefab", softGlowTex);
            var iceShieldVfx = CreateShieldVfxPrefab("Assets/Prefabs/VFX/IceShieldVFX.prefab", softGlowTex);
            var waterHealVfx = CreateRadialVfxPrefab("Assets/Prefabs/VFX/WaterHealVFX.prefab", new Color(0.18f, 0.80f, 0.64f), 45, 1.2f, softGlowTex);
            var windChargeVfx = CreateRadialVfxPrefab("Assets/Prefabs/VFX/WindChargeVFX.prefab", new Color(0.90f, 0.78f, 0.42f), 40, 1.6f, softGlowTex);
            var lightningVfx = CreateRadialVfxPrefab("Assets/Prefabs/VFX/LightningStrikeVFX.prefab", new Color(0.75f, 0.84f, 1.0f), 55, 3.8f, softGlowTex);

            var liveFire = (GameObject)PrefabUtility.InstantiatePrefab(fireVfx, battleRoot.transform);
            liveFire.name = "PreviewFireStream";
            liveFire.transform.localPosition = new Vector3(-0.62f, 1.28f, 0.04f);
            liveFire.transform.localRotation = Quaternion.Euler(0f, 90f, 0f);

            var liveShield = (GameObject)PrefabUtility.InstantiatePrefab(iceShieldVfx, battleRoot.transform);
            liveShield.name = "PreviewIceShield";
            liveShield.transform.localPosition = new Vector3(0.66f, 1.06f, 0.04f);

            // 克制曝光的动态暖焰点光与青玉护盾点光（真实映照现代水磨石地面）
            var impactLightGo = new GameObject("DynamicImpactFloorLight");
            impactLightGo.transform.SetParent(battleRoot.transform, false);
            impactLightGo.transform.position = new Vector3(-0.08f, 0.92f, -0.35f);
            var impactLight = impactLightGo.AddComponent<Light>();
            impactLight.type = LightType.Point;
            impactLight.color = new Color(1.0f, 0.46f, 0.14f);
            impactLight.range = 5.5f;
            impactLight.intensity = 1.25f;

            var shieldLightGo = new GameObject("IceShieldGlowLight");
            shieldLightGo.transform.SetParent(battleRoot.transform, false);
            shieldLightGo.transform.position = new Vector3(0.58f, 1.06f, -0.35f);
            var shieldLight = shieldLightGo.AddComponent<Light>();
            shieldLight.type = LightType.Point;
            shieldLight.color = new Color(0.18f, 0.72f, 0.65f); // 青瓷松绿现代护盾光
            shieldLight.range = 3.6f;
            shieldLight.intensity = 0.62f;

            var battleCamAnchor = new GameObject("BattleCameraAnchor");
            battleCamAnchor.transform.SetParent(battleRoot.transform, false);
            battleCamAnchor.transform.position = new Vector3(0f, 1.24f, -3.55f);
            battleCamAnchor.transform.LookAt(new Vector3(0f, 0.98f, 0f));

            battleRoot.SetActive(false);

            // ================= 4. Flutter 桥接枢纽 =================
            var hub = new GameObject("FlutterBridgeReceiver");
            var bridge = hub.AddComponent<Bridge.FlutterBridgeReceiver>();
            var router = hub.AddComponent<Core.UnitySceneRouter>();
            var binder = hub.AddComponent<Avatar.AvaturnHumanoidBinder>();
            var signCtrl = hub.AddComponent<SignLanguage.SignAnimatorController>();
            var battleDir = hub.AddComponent<Battle.BattleStageDirector>();

            router.studioRoot = studioRoot;
            router.dialogueEnvironmentRoot = dialogueRoot;
            router.battleArenaRoot = battleRoot;
            router.main3DCamera = cam;
            router.studioCameraAnchor = studioCamAnchor.transform;
            router.learnOrbitPivot = orbitPivot.transform;
            router.battleCameraAnchor = battleCamAnchor.transform;

            binder.signerMount = signerMount.transform;
            binder.battlePlayerMount = playerMount.transform;
            binder.battleOpponentMount = oppMount.transform;
            signCtrl.orbitPivot = orbitPivot.transform;

            battleDir.playerRoot = playerMount.transform;
            battleDir.opponentRoot = oppMount.transform;
            battleDir.dynamicImpactLight = impactLight;
            battleDir.battleCamera = cam;
            battleDir.fireArcVfx = fireVfx;
            battleDir.iceShieldVfx = iceShieldVfx;
            battleDir.waterHealVfx = waterHealVfx;
            battleDir.windChargeVfx = windChargeVfx;
            battleDir.lightningStrikeVfx = lightningVfx;

            bridge.sceneRouter = router;
            bridge.avatarBinder = binder;
            bridge.signAnimator = signCtrl;
            bridge.battleDirector = battleDir;

            camGo.transform.SetPositionAndRotation(studioCamAnchor.transform.position, studioCamAnchor.transform.rotation);

            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log($"[ShengZhiXing] Built Modern-Chinese URP 3D scene cleanly at {ScenePath}");
        }

        public static void RenderRealGpuPreviews()
        {
            EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            var router = Object.FindFirstObjectByType<Core.UnitySceneRouter>();
            if (router == null || router.main3DCamera == null) return;

            string outDir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "output", "screenshots"));
            string flutterAssetsDir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "mobile_flutter", "assets", "renders"));
            Directory.CreateDirectory(outDir);
            Directory.CreateDirectory(flutterAssetsDir);

            // 1. 沟通棚拍正面视图（先执行 2 次 Shader/纹理预热渲染，彻底避免首帧材质未就绪）
            RenderSettings.fog = false;
            router.studioRoot.SetActive(true);
            router.battleArenaRoot.SetActive(false);
            router.main3DCamera.backgroundColor = new Color(0.86f, 0.85f, 0.83f);
            router.main3DCamera.fieldOfView = 27f;
            router.main3DCamera.transform.SetPositionAndRotation(router.studioCameraAnchor.position, router.studioCameraAnchor.rotation);
            router.learnOrbitPivot.rotation = Quaternion.identity;
            WarmupCamera(router.main3DCamera, 512, 320);
            WarmupCamera(router.main3DCamera, 1200, 760);
            CaptureCameraToPng(router.main3DCamera, 1200, 760, Path.Combine(outDir, "unity_urp_studio.png"));
            File.Copy(Path.Combine(outDir, "unity_urp_studio.png"), Path.Combine(flutterAssetsDir, "unity_urp_studio.png"), true);

            // 2. 学习实验室 360° 轨道 32° 侧视角
            router.learnOrbitPivot.rotation = Quaternion.Euler(0f, 32f, 0f);
            CaptureCameraToPng(router.main3DCamera, 1200, 760, Path.Combine(outDir, "unity_urp_learn_orbit.png"));
            File.Copy(Path.Combine(outDir, "unity_urp_learn_orbit.png"), Path.Combine(flutterAssetsDir, "unity_urp_learn_orbit.png"), true);
            router.learnOrbitPivot.rotation = Quaternion.identity;

            // 3. 活动二：中国现代都市天台 100 血 3D 战斗实机渲染
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = new Color(0.76f, 0.80f, 0.83f);
            RenderSettings.fogStartDistance = 8.5f;
            RenderSettings.fogEndDistance = 24f;

            router.studioRoot.SetActive(false);
            router.battleArenaRoot.SetActive(true);
            router.main3DCamera.backgroundColor = new Color(0.76f, 0.80f, 0.83f);
            router.main3DCamera.fieldOfView = 35f;
            router.main3DCamera.transform.SetPositionAndRotation(router.battleCameraAnchor.position, router.battleCameraAnchor.rotation);

            foreach (var ps in router.battleArenaRoot.GetComponentsInChildren<ParticleSystem>())
            {
                ps.Simulate(0.36f, true, true);
            }
            WarmupCamera(router.main3DCamera, 512, 320);
            CaptureCameraToPng(router.main3DCamera, 1200, 760, Path.Combine(outDir, "unity_urp_battle.png"));
            File.Copy(Path.Combine(outDir, "unity_urp_battle.png"), Path.Combine(flutterAssetsDir, "unity_urp_battle.png"), true);

            RenderSettings.fog = false;
            router.studioRoot.SetActive(true);
            router.battleArenaRoot.SetActive(false);
            Debug.Log($"[ShengZhiXing] Rendered 3 Modern-Chinese RTX 5060 Unity URP PNGs into {outDir}");
        }

        /// <summary>
        /// 去除皮肤塑料油光，持久化保存定制材质到 Assets/Materials/Avatars/，
        /// 并将发色/服饰微调为中国现代自然黑发与克制都市着装色调。
        /// </summary>
        private static void ApplyModernEastAsianMaterialStyle(GameObject avatar, string prefix, bool isFemaleSigner)
        {
            EnsureFolder("Assets/Materials/Avatars");
            int matIdx = 0;

            foreach (var r in avatar.GetComponentsInChildren<Renderer>())
            {
                var mats = r.sharedMaterials;
                var newMats = new Material[mats.Length];
                for (int i = 0; i < mats.Length; i++)
                {
                    if (mats[i] == null) continue;
                    var m = new Material(mats[i]);
                    string mName = (m.name + " " + r.name).ToLowerInvariant();
                    Debug.Log($"[ShengZhiXing Mat] {prefix} | renderer={r.name} | mat={mats[i].name}");

                    // 全面压低油亮塑料高光，呈现哑光自然肌肤与布料质感
                    if (m.HasProperty("_Smoothness")) m.SetFloat("_Smoothness", Mathf.Min(m.GetFloat("_Smoothness"), 0.18f));
                    if (m.HasProperty("roughnessFactor")) m.SetFloat("roughnessFactor", Mathf.Max(m.GetFloat("roughnessFactor"), 0.80f));
                    if (m.HasProperty("_Metallic")) m.SetFloat("_Metallic", Mathf.Min(m.GetFloat("_Metallic"), 0.03f));

                    // 东方自然黑发与深棕胡须/眉色微调
                    if (mName.Contains("hair") || mName.Contains("brow") || mName.Contains("beard"))
                    {
                        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", new Color(0.14f, 0.13f, 0.13f));
                        if (m.HasProperty("baseColorFactor")) m.SetColor("baseColorFactor", new Color(0.14f, 0.13f, 0.13f));
                    }
                    else if (!isFemaleSigner && (mName.Contains("top") || mName.Contains("shirt") || mName.Contains("outfit") || (mName.Contains("body") && !mName.Contains("head"))))
                    {
                        // 男士对手微调为沉稳现代中国风藏青/深灰着装
                        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", new Color(0.24f, 0.29f, 0.34f));
                        if (m.HasProperty("baseColorFactor")) m.SetColor("baseColorFactor", new Color(0.24f, 0.29f, 0.34f));
                    }

                    string matPath = $"Assets/Materials/Avatars/{prefix}_Mat_{matIdx++}.mat";
                    AssetDatabase.DeleteAsset(matPath);
                    AssetDatabase.CreateAsset(m, matPath);
                    newMats[i] = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                }
                r.sharedMaterials = newMats;
            }
        }

        private static Texture2D GenerateSoftRadialParticleTexture(string assetPath)
        {
            int sz = 128;
            var tex = new Texture2D(sz, sz, TextureFormat.RGBA32, false);
            float half = sz * 0.5f;
            for (int y = 0; y < sz; y++)
            {
                for (int x = 0; x < sz; x++)
                {
                    float dx = (x - half) / half;
                    float dy = (y - half) / half;
                    float d = Mathf.Sqrt(dx * dx + dy * dy);
                    float a = Mathf.Clamp01(1f - d);
                    a = a * a * a; // 柔顺高斯衰减，绝无硬边方块！
                    tex.SetPixel(x, y, new Color(1f, 1f, 1f, a));
                }
            }
            tex.Apply();
            File.WriteAllBytes(assetPath, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceSynchronousImport);
            var importer = AssetImporter.GetAtPath(assetPath) as TextureImporter;
            if (importer != null)
            {
                importer.alphaIsTransparency = true;
                importer.wrapMode = TextureWrapMode.Clamp;
                importer.SaveAndReimport();
            }
            return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath);
        }

        private static Texture2D GenerateModernTerrazzoTexture(string assetPath)
        {
            int size = 512;
            var tex = new Texture2D(size, size, TextureFormat.RGB24, false);
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    int tx = x % 128;
                    int ty = y % 128;
                    bool seam = tx < 2 || ty < 2;
                    float fine = Mathf.PerlinNoise(x * 0.12f, y * 0.12f) * 0.06f + Mathf.PerlinNoise(x * 0.03f, y * 0.03f) * 0.08f;
                    float v = seam ? 0.34f : (0.58f + fine);
                    tex.SetPixel(x, y, new Color(v * 0.99f, v * 0.99f, v * 0.97f));
                }
            }
            tex.Apply();
            File.WriteAllBytes(assetPath, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceSynchronousImport);
            return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath);
        }

        private static Texture2D GenerateModernChineseSkylineTexture(string assetPath)
        {
            int w = 1024;
            int h = 512;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, false);

            // 现代中国一线城市（如杭州钱江新城/上海浦东）柔和晴雾高楼天际线
            int[] heights = { 130, 185, 240, 155, 290, 210, 165, 330, 260, 195, 225, 310, 175, 245, 190, 150 };
            for (int y = 0; y < h; y++)
            {
                float ty = y / (float)h;
                // 柔和天青暖白渐变天空
                Color sky = Color.Lerp(new Color(0.86f, 0.87f, 0.86f), new Color(0.60f, 0.70f, 0.78f), ty);
                for (int x = 0; x < w; x++)
                {
                    Color col = sky;
                    // 远层轻雾摩天楼群
                    int bIdxFar = ((x + 28) / 56) % heights.Length;
                    int bHFar = (int)(heights[bIdxFar] * 0.92f);
                    if (y < bHFar && ((x + 28) % 56) > 8)
                    {
                        col = Color.Lerp(new Color(0.73f, 0.77f, 0.80f), new Color(0.62f, 0.67f, 0.72f), y / (float)Mathf.Max(1, bHFar));
                    }
                    // 近层现代玻璃大厦剪影 + 细微窗格肌理
                    int bIdxNear = (x / 64) % heights.Length;
                    int bHNear = (int)(heights[(bIdxNear + 5) % heights.Length] * 0.74f);
                    if (y < bHNear && (x % 64) > 12)
                    {
                        bool winLine = (y % 12 < 2) || ((x % 64) % 10 < 2);
                        Color tower = winLine ? new Color(0.56f, 0.62f, 0.66f) : new Color(0.48f, 0.54f, 0.59f);
                        col = Color.Lerp(new Color(0.74f, 0.77f, 0.79f), tower, Mathf.Clamp01(ty * 2.4f));
                    }
                    tex.SetPixel(x, y, col);
                }
            }
            tex.Apply();
            File.WriteAllBytes(assetPath, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceSynchronousImport);
            return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath);
        }

        private static void SaveAssetClean(Object asset, string path)
        {
            if (AssetDatabase.LoadAssetAtPath<Object>(path) != null)
                AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(asset, path);
        }

        private static Material CreateUrpUnlitTextureMaterial(string path, Texture2D tex)
        {
            var shader = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Unlit/Texture");
            var mat = new Material(shader);
            mat.SetTexture("_BaseMap", tex);
            mat.SetColor("_BaseColor", Color.white);
            SaveAssetClean(mat, path);
            return mat;
        }

        private static Material CreateTranslucentGlassMaterial(string path, Color color)
        {
            var shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
            var mat = new Material(shader);
            mat.SetFloat("_Surface", 1f);
            mat.SetFloat("_Blend", 0f);
            mat.SetOverrideTag("RenderType", "Transparent");
            mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
            mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
            mat.SetInt("_ZWrite", 0);
            mat.renderQueue = (int)RenderQueue.Transparent;
            mat.SetColor("_BaseColor", color);
            mat.SetFloat("_Smoothness", 0.92f);
            SaveAssetClean(mat, path);
            return mat;
        }

        private static void CreateGlobalPostProcessVolume()
        {
            var volGo = new GameObject("GlobalPostProcessVolume");
            var vol = volGo.AddComponent<Volume>();
            vol.isGlobal = true;
            var profile = ScriptableObject.CreateInstance<VolumeProfile>();
            SaveAssetClean(profile, "Assets/Settings/ShengZhiXing_PostProfile.asset");

            var tonemap = profile.Add<Tonemapping>(true);
            tonemap.mode.Override(TonemappingMode.ACES);

            var bloom = profile.Add<Bloom>(true);
            bloom.threshold.Override(1.30f);
            bloom.intensity.Override(0.24f);
            bloom.scatter.Override(0.55f);

            var colorAdj = profile.Add<ColorAdjustments>(true);
            colorAdj.postExposure.Override(-0.18f);
            colorAdj.contrast.Override(8f);
            colorAdj.saturation.Override(2f);

            vol.sharedProfile = profile;
            AssetDatabase.SaveAssets();
        }

        private static void WarmupCamera(Camera cam, int width, int height)
        {
            var rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
            var prev = cam.targetTexture;
            cam.targetTexture = rt;
            cam.Render();
            cam.targetTexture = prev;
            Object.DestroyImmediate(rt);
        }

        private static void CaptureCameraToPng(Camera cam, int width, int height, string filePath)
        {
            var rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
            rt.antiAliasing = 4;
            var prevTarget = cam.targetTexture;
            var prevActive = RenderTexture.active;

            cam.targetTexture = rt;
            cam.Render();
            RenderTexture.active = rt;

            var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            tex.Apply();
            File.WriteAllBytes(filePath, tex.EncodeToPNG());

            cam.targetTexture = prevTarget;
            RenderTexture.active = prevActive;
            Object.DestroyImmediate(tex);
            Object.DestroyImmediate(rt);
        }

        private static GameObject InstantiateNormalizedGlb(string assetPath, Transform parent, float targetHeight, float yawDeg)
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
            if (prefab == null) return null;
            var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab, parent);
            go.transform.localPosition = Vector3.zero;
            go.transform.localRotation = Quaternion.Euler(0f, yawDeg, 0f);
            go.transform.localScale = Vector3.one;

            var renderers = go.GetComponentsInChildren<Renderer>();
            if (renderers.Length > 0)
            {
                Bounds b = renderers[0].bounds;
                for (int i = 1; i < renderers.Length; i++) b.Encapsulate(renderers[i].bounds);
                float h = Mathf.Max(0.01f, b.size.y);
                go.transform.localScale = Vector3.one * (targetHeight / h);

                Bounds b2 = renderers[0].bounds;
                for (int i = 1; i < renderers.Length; i++) b2.Encapsulate(renderers[i].bounds);
                go.transform.position += new Vector3(0f, parent.position.y - b2.min.y, 0f);
            }
            return go;
        }

        private static void PoseSignerNaturally(GameObject avatar)
        {
            Transform lArm = FindBone(avatar, "LeftArm");
            Transform lFore = FindBone(avatar, "LeftForeArm");
            Transform lHand = FindBone(avatar, "LeftHand");
            Transform rArm = FindBone(avatar, "RightArm");
            Transform rFore = FindBone(avatar, "RightForeArm");
            Transform rHand = FindBone(avatar, "RightHand");

            Vector3 fwd = avatar.transform.forward;
            Vector3 right = avatar.transform.right;
            Vector3 up = Vector3.up;

            AimBone(lArm, lFore, (-right * 0.25f - up * 0.85f + fwd * 0.35f).normalized);
            AimBone(lFore, lHand, (right * 0.65f + up * 0.25f + fwd * 0.70f).normalized);
            AimBone(rArm, rFore, (right * 0.35f - up * 0.72f + fwd * 0.55f).normalized);
            AimBone(rFore, rHand, (-right * 0.30f + up * 0.72f + fwd * 0.62f).normalized);
        }

        private static void PoseBattleCastForward(GameObject avatar, bool isCaster)
        {
            Transform lArm = FindBone(avatar, "LeftArm");
            Transform lFore = FindBone(avatar, "LeftForeArm");
            Transform lHand = FindBone(avatar, "LeftHand");
            Transform rArm = FindBone(avatar, "RightArm");
            Transform rFore = FindBone(avatar, "RightForeArm");
            Transform rHand = FindBone(avatar, "RightHand");

            Vector3 fwd = avatar.transform.forward;
            Vector3 right = avatar.transform.right;
            Vector3 up = Vector3.up;

            if (isCaster)
            {
                AimBone(rArm, rFore, (fwd * 0.92f + up * 0.08f + right * 0.12f).normalized);
                AimBone(rFore, rHand, (fwd * 0.98f + up * 0.04f).normalized);
                AimBone(lArm, lFore, (-right * 0.45f - up * 0.78f + fwd * 0.35f).normalized);
                AimBone(lFore, lHand, (right * 0.50f + up * 0.35f + fwd * 0.78f).normalized);
            }
            else
            {
                AimBone(lArm, lFore, (fwd * 0.75f - up * 0.32f - right * 0.22f).normalized);
                AimBone(lFore, lHand, (fwd * 0.65f + up * 0.68f + right * 0.25f).normalized);
                AimBone(rArm, rFore, (fwd * 0.75f - up * 0.32f + right * 0.22f).normalized);
                AimBone(rFore, rHand, (fwd * 0.65f + up * 0.68f - right * 0.25f).normalized);
            }
        }

        private static void AimBone(Transform bone, Transform child, Vector3 worldTargetDir)
        {
            if (bone == null || child == null) return;
            Vector3 currentDir = (child.position - bone.position).normalized;
            if (currentDir.sqrMagnitude < 1e-5f) return;
            bone.rotation = Quaternion.FromToRotation(currentDir, worldTargetDir) * bone.rotation;
        }

        private static Transform FindBone(GameObject root, string suffix)
        {
            foreach (var tr in root.GetComponentsInChildren<Transform>())
            {
                if (tr.name.Equals(suffix) || tr.name.EndsWith(suffix)) return tr;
            }
            return null;
        }

        private static GameObject CreateFlameArcVfxPrefab(string path, Texture2D softTex)
        {
            var go = new GameObject("FireArcVFX");
            var ps = go.AddComponent<ParticleSystem>();
            var main = ps.main;
            main.duration = 1.2f;
            main.loop = true;
            main.startLifetime = new ParticleSystem.MinMaxCurve(0.26f, 0.48f);
            main.startSpeed = new ParticleSystem.MinMaxCurve(2.4f, 3.6f);
            main.startSize = new ParticleSystem.MinMaxCurve(0.10f, 0.25f);
            main.startColor = new ParticleSystem.MinMaxGradient(new Color(1.0f, 0.76f, 0.24f, 0.80f), new Color(0.96f, 0.30f, 0.06f, 0.75f));
            var emission = ps.emission;
            emission.rateOverTime = 240;
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Cone;
            shape.angle = 7f;
            shape.radius = 0.04f;
            var noise = ps.noise;
            noise.enabled = true;
            noise.strength = 0.18f;
            noise.frequency = 2.4f;
            go.GetComponent<ParticleSystemRenderer>().sharedMaterial =
                CreateParticleAdditiveMaterial("Assets/Prefabs/VFX/FireArc_Mat.mat", new Color(1.0f, 0.44f, 0.10f, 0.75f), softTex);
            var prefab = PrefabUtility.SaveAsPrefabAsset(go, path);
            Object.DestroyImmediate(go);
            return prefab;
        }

        private static Texture2D GenerateModernJadeShieldTexture(string assetPath)
        {
            int sz = 256;
            var tex = new Texture2D(sz, sz, TextureFormat.RGBA32, false);
            float half = sz * 0.5f;
            for (int y = 0; y < sz; y++)
            {
                for (int x = 0; x < sz; x++)
                {
                    float dx = (x - half) / half;
                    float dy = (y - half) / half;
                    float r = Mathf.Sqrt(dx * dx + dy * dy);
                    if (r > 0.98f)
                    {
                        tex.SetPixel(x, y, new Color(0f, 0f, 0f, 0f));
                        continue;
                    }
                    // 新中式松绿青玉环形全息结界：通透内壁 + 双层细光环 + 几何纹路
                    float outerRing = Mathf.Exp(-Mathf.Pow((r - 0.88f) / 0.045f, 2f));
                    float innerRing = Mathf.Exp(-Mathf.Pow((r - 0.64f) / 0.025f, 2f)) * 0.65f;
                    float angle = Mathf.Atan2(dy, dx);
                    float hexGrid = Mathf.Pow(Mathf.Abs(Mathf.Sin(angle * 6f)), 8f) * Mathf.SmoothStep(0.35f, 0.88f, r) * 0.35f;
                    float centerTint = Mathf.SmoothStep(0.95f, 0.15f, r) * 0.16f;
                    float alpha = Mathf.Clamp01(outerRing * 0.88f + innerRing * 0.55f + hexGrid + centerTint);
                    Color c = Color.Lerp(new Color(0.12f, 0.64f, 0.58f), new Color(0.62f, 0.96f, 0.92f), Mathf.Clamp01(outerRing + innerRing));
                    tex.SetPixel(x, y, new Color(c.r, c.g, c.b, alpha));
                }
            }
            tex.Apply();
            File.WriteAllBytes(assetPath, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceSynchronousImport);
            var importer = AssetImporter.GetAtPath(assetPath) as TextureImporter;
            if (importer != null)
            {
                importer.alphaIsTransparency = true;
                importer.wrapMode = TextureWrapMode.Clamp;
                importer.SaveAndReimport();
            }
            return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath);
        }

        private static GameObject CreateShieldVfxPrefab(string path, Texture2D softTex)
        {
            var go = new GameObject("IceShieldVFX");

            // 中国现代松绿青玉环形全息能量结界（双面通透光环，彻底摒弃实心白蛋）
            var shieldTex = GenerateModernJadeShieldTexture("Assets/Textures/ModernJadeShield.png");
            var ringFront = GameObject.CreatePrimitive(PrimitiveType.Quad);
            ringFront.name = "JadeEnergyBarrier";
            ringFront.transform.SetParent(go.transform, false);
            ringFront.transform.localRotation = Quaternion.Euler(0f, 62f, 0f);
            ringFront.transform.localScale = new Vector3(1.25f, 1.38f, 1f);

            var shader = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Unlit/Transparent");
            var mat = new Material(shader);
            mat.SetFloat("_Surface", 1f);
            mat.SetFloat("_Blend", 0f);
            mat.SetFloat("_Cull", 0f); // 双面渲染
            mat.SetOverrideTag("RenderType", "Transparent");
            mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
            mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
            mat.SetInt("_ZWrite", 0);
            mat.renderQueue = (int)RenderQueue.Transparent;
            mat.SetTexture("_BaseMap", shieldTex);
            mat.SetColor("_BaseColor", new Color(0.85f, 1.0f, 0.98f, 0.85f));
            AssetDatabase.DeleteAsset("Assets/Prefabs/VFX/IceShieldDome_Mat.mat");
            AssetDatabase.CreateAsset(mat, "Assets/Prefabs/VFX/IceShieldDome_Mat.mat");
            ringFront.GetComponent<MeshRenderer>().sharedMaterial = mat;

            var ps = go.AddComponent<ParticleSystem>();
            var main = ps.main;
            main.duration = 1.5f;
            main.loop = true;
            main.startLifetime = 0.7f;
            main.startSpeed = 0.18f;
            main.startSize = new ParticleSystem.MinMaxCurve(0.05f, 0.12f);
            main.startColor = new Color(0.40f, 0.92f, 0.86f, 0.72f);
            var emission = ps.emission;
            emission.rateOverTime = 55;
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Circle;
            shape.radius = 0.56f;
            go.GetComponent<ParticleSystemRenderer>().sharedMaterial =
                CreateParticleAdditiveMaterial("Assets/Prefabs/VFX/IceSpark_Mat.mat", new Color(0.35f, 0.90f, 0.84f, 0.72f), softTex);

            var prefab = PrefabUtility.SaveAsPrefabAsset(go, path);
            Object.DestroyImmediate(go);
            return prefab;
        }

        private static GameObject CreateRadialVfxPrefab(string path, Color tint, int rate, float speed, Texture2D softTex)
        {
            var go = new GameObject(Path.GetFileNameWithoutExtension(path));
            var ps = go.AddComponent<ParticleSystem>();
            var main = ps.main;
            main.duration = 1.0f;
            main.loop = false;
            main.startLifetime = 0.6f;
            main.startSpeed = speed;
            main.startSize = 0.22f;
            main.startColor = tint;
            var emission = ps.emission;
            emission.rateOverTime = rate;
            go.GetComponent<ParticleSystemRenderer>().sharedMaterial =
                CreateParticleAdditiveMaterial(path.Replace(".prefab", "_Mat.mat"), tint, softTex);
            var prefab = PrefabUtility.SaveAsPrefabAsset(go, path);
            Object.DestroyImmediate(go);
            return prefab;
        }

        private static Material CreateParticleAdditiveMaterial(string path, Color color, Texture2D softTex)
        {
            var shader = Shader.Find("Universal Render Pipeline/Particles/Unlit") ?? Shader.Find("Particles/Standard Unlit");
            var mat = new Material(shader);
            mat.SetFloat("_Surface", 1f);
            mat.SetFloat("_Blend", 2f);
            mat.SetColor("_BaseColor", color);
            if (softTex != null) mat.SetTexture("_BaseMap", softTex);
            SaveAssetClean(mat, path);
            return mat;
        }

        private static UniversalRenderPipelineAsset EnsureUrpAsset()
        {
            const string assetPath = "Assets/Settings/ShengZhiXing_URP.asset";
            const string rendererPath = "Assets/Settings/ShengZhiXing_URP_Renderer.asset";
            var existing = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>(assetPath);
            if (existing != null) return existing;

            var rendererData = ScriptableObject.CreateInstance<UniversalRendererData>();
            AssetDatabase.CreateAsset(rendererData, rendererPath);
            var pipelineAsset = UniversalRenderPipelineAsset.Create(rendererData);
            pipelineAsset.supportsHDR = true;
            pipelineAsset.msaaSampleCount = 4;
            pipelineAsset.shadowDistance = 35f;
            AssetDatabase.CreateAsset(pipelineAsset, assetPath);
            AssetDatabase.SaveAssets();
            return pipelineAsset;
        }

        private static Material CreateUrpLitMaterial(string path, Color baseColor, float smoothness, float metallic, Texture2D albedoTex = null, Vector2? tiling = null)
        {
            var shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
            var mat = new Material(shader);
            mat.SetColor("_BaseColor", baseColor);
            mat.SetFloat("_Smoothness", smoothness);
            mat.SetFloat("_Metallic", metallic);
            if (albedoTex != null)
            {
                mat.SetTexture("_BaseMap", albedoTex);
                if (tiling.HasValue) mat.SetTextureScale("_BaseMap", tiling.Value);
            }
            SaveAssetClean(mat, path);
            return mat;
        }

        private static void CreateDirectionalLight(string name, Transform parent, Vector3 euler, Color color, float intensity)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.rotation = Quaternion.Euler(euler);
            var l = go.AddComponent<Light>();
            l.type = LightType.Directional;
            l.color = color;
            l.intensity = intensity;
            l.shadows = LightShadows.Soft;
        }

        private static void EnsureFolder(string path)
        {
            if (!Directory.Exists(path)) Directory.CreateDirectory(path);
        }
    }
}
#endif
