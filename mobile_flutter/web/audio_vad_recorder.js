/**
 * 声之形 · 本地纯浏览器 WebAudio 16kHz PCM VAD 收音模块（零谷歌依赖，全兼容小米/夸克/Edge/Chrome）
 * - 无声音时严格保持待机静默，不打扰数字人待机动画；
 * - 内置 450ms 前置环形预录缓存（绝不吞掉「你好」首音节）+ 自适应环境底噪门限；
 * - 检测到完整一句话并停顿 750ms 后，直接打包 16kHz 单声道 WAV 极速上传 `/api/live/asr`（本地 CPU faster-whisper），
 *   通过 `window.postMessage` 将完整文字实时回传 Flutter。
 */
(function () {
  const TARGET_SR = 16000;
  const PRE_ROLL_SAMPLES = Math.round(TARGET_SR * 0.45);
  const MIN_SPEECH_SAMPLES = Math.round(TARGET_SR * 0.30);
  const MAX_SPEECH_MS = 10000;
  const SILENCE_END_MS = 760;

  let apiBase = '';
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let procNode = null;
  let muteGain = null;

  let running = false;
  let muted = false;
  let speaking = false;
  let speechStartAt = 0;
  let lastVoiceAt = 0;
  let loudBlocks = 0;
  let noiseFloor = 0.009;
  let preRoll = new Float32Array(0);
  let speechChunks = [];
  let speechSampleCount = 0;
  let inFlight = false;

  function emitState(state, message) {
    try {
      window.postMessage({ type: 'SZX_MIC_STATE', state: state, message: message || '' }, '*');
    } catch (_) {}
  }

  function emitTranscript(text, elapsedMs) {
    try {
      window.postMessage(
        { type: 'SZX_MIC_TRANSCRIPT', text: text, elapsedMs: elapsedMs || 0 },
        '*'
      );
    } catch (_) {}
  }

  function downsampleTo16k(input, inRate) {
    if (inRate === TARGET_SR) return new Float32Array(input);
    const ratio = inRate / TARGET_SR;
    const outLen = Math.max(1, Math.round(input.length / ratio));
    const out = new Float32Array(outLen);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < outLen) {
      const nextOffsetBuffer = Math.min(input.length, Math.round((offsetResult + 1) * ratio));
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
        accum += input[i];
        count++;
      }
      out[offsetResult] = count > 0 ? accum / count : 0;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return out;
  }

  function encodeWav16k(chunks, totalSamples) {
    const buffer = new ArrayBuffer(44 + totalSamples * 2);
    const view = new DataView(buffer);
    function writeStr(off, s) {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    }
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + totalSamples * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, TARGET_SR, true);
    view.setUint32(28, TARGET_SR * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, totalSamples * 2, true);

    let offset = 44;
    for (let c = 0; c < chunks.length; c++) {
      const ch = chunks[c];
      for (let i = 0; i < ch.length; i++) {
        const s = Math.max(-1, Math.min(1, ch[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  function appendPreRoll(pcm) {
    const merged = new Float32Array(Math.min(PRE_ROLL_SAMPLES, preRoll.length + pcm.length));
    const total = preRoll.length + pcm.length;
    if (total <= PRE_ROLL_SAMPLES) {
      merged.set(preRoll, 0);
      merged.set(pcm, preRoll.length);
    } else {
      const drop = total - PRE_ROLL_SAMPLES;
      if (drop < preRoll.length) {
        const keep = preRoll.subarray(drop);
        merged.set(keep, 0);
        merged.set(pcm, keep.length);
      } else {
        merged.set(pcm.subarray(pcm.length - PRE_ROLL_SAMPLES), 0);
      }
    }
    preRoll = merged;
  }

  async function finalizeUtterance() {
    if (!speaking) return;
    speaking = false;
    loudBlocks = 0;
    const chunks = speechChunks;
    const count = speechSampleCount;
    speechChunks = [];
    speechSampleCount = 0;

    if (muted || count < MIN_SPEECH_SAMPLES || !apiBase) {
      emitState(muted ? 'muted' : 'listening', '');
      return;
    }
    if (inFlight) {
      emitState('listening', '');
      return;
    }

    inFlight = true;
    emitState('transcribing', '语音识别中...');
    try {
      const wavBlob = encodeWav16k(chunks, count);
      const fd = new FormData();
      fd.append('audio', wavBlob, 'speech.wav');
      const resp = await fetch(apiBase.replace(/\/$/, '') + '/api/live/asr', {
        method: 'POST',
        body: fd,
      });
      if (resp.ok) {
        const data = await resp.json();
        const text = (data && data.text ? String(data.text) : '').trim();
        if (text && !muted) {
          emitTranscript(text, data.elapsed_ms || 0);
        }
      }
    } catch (err) {
      console.warn('[SzxMicVad] ASR upload error:', err);
    } finally {
      inFlight = false;
      if (running) {
        emitState(muted ? 'muted' : 'listening', '');
      }
    }
  }

  let speechRec = null;

  function startBrowserSpeechRec() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      emitState('error', '当前浏览器不支持免后端语音识别，请点击下方字幕手动输入');
      return false;
    }
    try {
      if (speechRec) {
        try { speechRec.stop(); } catch (_) {}
      }
      speechRec = new SR();
      speechRec.lang = 'zh-CN';
      speechRec.continuous = true;
      speechRec.interimResults = false;
      speechRec.onstart = function () {
        running = true;
        emitState(muted ? 'muted' : 'listening', '');
      };
      speechRec.onresult = function (event) {
        if (muted) return;
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const r = event.results[i];
          if (r.isFinal && r[0] && r[0].transcript) {
            const txt = String(r[0].transcript).trim();
            if (txt) emitTranscript(txt, 0);
          }
        }
      };
      speechRec.onerror = function () {
        emitState('need_tap', '点击开启收音，或点下方输入');
      };
      speechRec.onend = function () {
        running = false;
        emitState('stopped', '点击恢复收音');
      };
      speechRec.start();
      return true;
    } catch (_) {
      emitState('need_tap', '点击开启收音，或点下方输入');
      return false;
    }
  }

  async function start(baseUrl) {
    apiBase = baseUrl ? String(baseUrl) : '';
    if (!apiBase) {
      return startBrowserSpeechRec();
    }
    if (running) {
      if (audioCtx && audioCtx.state === 'suspended') {
        try {
          await audioCtx.resume();
        } catch (_) {}
      }
      emitState(muted ? 'muted' : 'listening', '');
      return true;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      emitState('error', '当前浏览器不支持麦克风收音，可点击下方字幕手动输入');
      return false;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
        video: false,
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      if (audioCtx.state === 'suspended') {
        try {
          await audioCtx.resume();
        } catch (_) {}
      }
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      procNode = audioCtx.createScriptProcessor(4096, 1, 1);
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;

      const inRate = audioCtx.sampleRate || 48000;
      noiseFloor = 0.009;
      preRoll = new Float32Array(0);
      speechChunks = [];
      speechSampleCount = 0;
      speaking = false;
      loudBlocks = 0;
      running = true;

      procNode.onaudioprocess = function (ev) {
        if (!running) return;
        if (muted) {
          speaking = false;
          speechChunks = [];
          speechSampleCount = 0;
          loudBlocks = 0;
          return;
        }
        const raw = ev.inputBuffer.getChannelData(0);
        const pcm = downsampleTo16k(raw, inRate);
        let sumSq = 0;
        for (let i = 0; i < pcm.length; i++) sumSq += pcm[i] * pcm[i];
        const rms = Math.sqrt(sumSq / Math.max(1, pcm.length));
        const now = performance.now();
        const threshold = Math.max(0.016, Math.min(0.055, noiseFloor * 2.5));

        if (!speaking) {
          appendPreRoll(pcm);
          if (rms > threshold) {
            loudBlocks += 1;
            if (loudBlocks >= 2) {
              speaking = true;
              speechStartAt = now;
              lastVoiceAt = now;
              speechChunks = preRoll.length > 0 ? [preRoll, pcm] : [pcm];
              speechSampleCount = preRoll.length + pcm.length;
              preRoll = new Float32Array(0);
              emitState('speaking', '正在聆听说话...');
            }
          } else {
            loudBlocks = 0;
            noiseFloor = Math.max(0.005, Math.min(0.025, noiseFloor * 0.94 + rms * 0.06));
          }
        } else {
          speechChunks.push(pcm);
          speechSampleCount += pcm.length;
          if (rms > threshold * 0.72) {
            lastVoiceAt = now;
          }
          if (now - lastVoiceAt >= SILENCE_END_MS || now - speechStartAt >= MAX_SPEECH_MS) {
            finalizeUtterance();
          }
        }
      };

      sourceNode.connect(procNode);
      procNode.connect(muteGain);
      muteGain.connect(audioCtx.destination);
      emitState(muted ? 'muted' : 'listening', '');
      return true;
    } catch (err) {
      console.warn('[SzxMicVad] start notice:', err);
      const name = err && err.name ? String(err.name) : '';
      if (name === 'NotAllowedError' || name === 'SecurityError') {
        emitState('need_tap', '点击开启麦克风收音');
      } else {
        emitState('need_tap', '点击开启收音');
      }
      return false;
    }
  }

  function stop() {
    running = false;
    speaking = false;
    speechChunks = [];
    speechSampleCount = 0;
    try {
      if (speechRec) {
        speechRec.stop();
        speechRec = null;
      }
      if (procNode) procNode.disconnect();
      if (sourceNode) sourceNode.disconnect();
      if (muteGain) muteGain.disconnect();
      if (audioCtx) audioCtx.close();
      if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
    } catch (_) {}
    procNode = null;
    sourceNode = null;
    muteGain = null;
    audioCtx = null;
    mediaStream = null;
    emitState('stopped', '收音已暂停');
  }

  function setMuted(flag) {
    muted = !!flag;
    if (muted) {
      speaking = false;
      speechChunks = [];
      speechSampleCount = 0;
      loudBlocks = 0;
      emitState('muted', '播报防回声保护中');
    } else if (running) {
      emitState('listening', '');
    }
  }

  function flushNow() {
    if (speaking && speechSampleCount >= MIN_SPEECH_SAMPLES) {
      finalizeUtterance();
    }
  }

  window.SzxMicVad = {
    start: start,
    stop: stop,
    setMuted: setMuted,
    flushNow: flushNow,
    isRunning: function () {
      return running;
    },
  };
})();
