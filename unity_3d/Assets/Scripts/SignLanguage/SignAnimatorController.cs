using System;
using System.Collections;
using System.Collections.Generic;
using Newtonsoft.Json;
using UnityEngine;

namespace ShengZhiXing.SignLanguage
{
    [Serializable]
    public class GlossPlayItem
    {
        public string gloss;
        public string clip_id;
        public float duration_sec;
        public string expression; // neutral | question | polite | urgent | negative
    }

    [Serializable]
    public class GlossQueuePayload
    {
        public List<GlossPlayItem> gloss_sequence;
    }

    /// <summary>
    /// 中国手语 3D 动捕驱动器：
    /// 支持 Gloss 动作队列 0.15s CrossFade 平滑过渡、0.5x~1.0x 变速学习、360° 视角旋转与 ARKit 52 表情同步。
    /// </summary>
    public class SignAnimatorController : MonoBehaviour
    {
        public Animator signerAnimator;
        public SkinnedMeshRenderer faceMeshRenderer;
        public Transform orbitPivot;
        public float crossFadeSeconds = 0.15f;

        private readonly Queue<GlossPlayItem> _queue = new();
        private bool _isPlaying;
        private float _playbackSpeed = 1.0f;

        public void EnqueueGlossJson(string json)
        {
            var payload = JsonConvert.DeserializeObject<GlossQueuePayload>(json);
            if (payload?.gloss_sequence == null) return;

            _queue.Clear();
            foreach (var item in payload.gloss_sequence)
            {
                _queue.Enqueue(item);
            }
            if (!_isPlaying)
            {
                StartCoroutine(PlayQueueRoutine());
            }
        }

        public void SetPlaybackSpeed(float speed)
        {
            _playbackSpeed = Mathf.Clamp(speed, 0.4f, 1.5f);
            if (signerAnimator != null)
            {
                signerAnimator.speed = _playbackSpeed;
            }
        }

        public void OrbitCameraHorizontal(float deltaDegrees)
        {
            if (orbitPivot != null)
            {
                orbitPivot.Rotate(Vector3.up, deltaDegrees, Space.World);
            }
        }

        private IEnumerator PlayQueueRoutine()
        {
            _isPlaying = true;
            while (_queue.Count > 0)
            {
                var cur = _queue.Dequeue();
                Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("SIGN_WORD_ACTIVE", new { gloss = cur.gloss, clip = cur.clip_id });

                ApplyFacialExpression(cur.expression);
                if (signerAnimator != null && !string.IsNullOrEmpty(cur.clip_id))
                {
                    signerAnimator.speed = _playbackSpeed;
                    int stateHash = Animator.StringToHash(cur.clip_id);
                    if (signerAnimator.HasState(0, stateHash))
                    {
                        signerAnimator.CrossFade(stateHash, crossFadeSeconds, 0);
                    }
                }

                float waitSec = Mathf.Max(0.45f, cur.duration_sec) / Mathf.Max(0.4f, _playbackSpeed);
                yield return new WaitForSeconds(waitSec);
            }

            ApplyFacialExpression("neutral");
            _isPlaying = false;
            Bridge.FlutterBridgeReceiver.Instance?.EmitToFlutter("SIGN_QUEUE_DONE", new { ok = true });
        }

        private void ApplyFacialExpression(string expr)
        {
            if (faceMeshRenderer == null || faceMeshRenderer.sharedMesh == null) return;
            SetBlendShape("browInnerUp", expr == "question" ? 65f : 0f);
            SetBlendShape("mouthSmileLeft", expr == "polite" ? 45f : 10f);
            SetBlendShape("mouthSmileRight", expr == "polite" ? 45f : 10f);
            SetBlendShape("browDownLeft", expr == "urgent" || expr == "negative" ? 55f : 0f);
            SetBlendShape("browDownRight", expr == "urgent" || expr == "negative" ? 55f : 0f);
        }

        private void SetBlendShape(string shapeName, float weight)
        {
            int idx = faceMeshRenderer.sharedMesh.GetBlendShapeIndex(shapeName);
            if (idx >= 0) faceMeshRenderer.SetBlendShapeWeight(idx, weight);
        }
    }
}
