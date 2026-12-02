/**
 * 声之形 · 专业级抗混叠 WebAudio 16kHz PCM VAD 连续排队收音模块
 * - 音频链路：麦克风 -> 85Hz 高通滤波（滤除空调/桌面低频轰鸣）-> 7200Hz 低通抗混叠滤波（保真 z/c/s/zh/ch/sh/j/q/x 辅音）-> 线性插值重采样至 16kHz；
 * - 杜绝“27倍噪声放大”：仅做去直流偏置与极温和限幅，不再暴力拉高底噪，彻底交给后端 Silero 神经网络 VAD + 阿里 Paraformer-zh 精准识别；
 * - 内置 16 句 FIFO 排队上传队列 + 15 秒请求超时熔断（绝不因单次弱网卡死收音系统）。
 */
(function () {
  const TARGET_SR = 16000;
  const PRE_ROLL_SAMPLES = Math.round(TARGET_SR * 0.42);
  const MIN_SPEECH_SAMPLES = Math.round(TARGET_SR * 0.36);
  const MAX_SPEECH_MS = 12000;
  const SILENCE_END_MS = 820;
  const MAX_UPLOAD_QUEUE = 16;
  const FETCH_TIMEOUT_MS = 15000;

  let apiBase = '';
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let hpFilter = null;
  let lpFilter = null;
  let procNode = null;
  let muteGain = null;

  let running = false;
  let muted = false;
  let speaking = false;
  let speechStartAt = 0;
  let lastVoiceAt = 0;
  let loudBlocks = 0;
  let peakInUtterance = 0;
  let rmsSumInUtterance = 0;
  let rmsBlocksInUtterance = 0;
  let noiseFloor = 0.008;
  let preRoll = new Float32Array(0);
  let speechChunks = [];
  let speechSampleCount = 0;

  const uploadQueue = [];
  let uploading = false;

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

  // 线性插值抗失真降采样至 16kHz（前置 7200Hz 低通滤波已消除混叠）
  function downsampleLinear16k(input, inRate) {
    if (inRate === TARGET_SR) return new Float32Array(input);
    const ratio = inRate / TARGET_SR;
    const outLen = Math.max(1, Math.floor(input.length / ratio));
    const out = new Float32Array(outLen);
    const maxIdx = input.length - 1;
    for (let i = 0; i < outLen; i++) {
      const srcPos = i * ratio;
      const idx = Math.floor(srcPos);
      const frac = srcPos - idx;
      const s0 = input[idx];
      const s1 = idx < maxIdx ? input[idx + 1] : s0;
      out[i] = s0 + (s1 - s0) * frac;
    }
    return out;
  }

  function encodeWav16kClean(chunks, totalSamples) {
    const mono = new Float32Array(totalSamples);
    let pos = 0;
    let sum = 0;
    for (let c = 0; c < chunks.length; c++) {
      const ch = chunks[c];
      mono.set(ch, pos);
      for (let i = 0; i < ch.length; i++) sum += ch[i];
      pos += ch.length;
    }
    // 仅去直流偏置 + 轻度安全限幅（最大 2.2x 温和增益，绝不暴力放大底噪！）
    const mean = totalSamples > 0 ? sum / totalSamples : 0;
    let peak = 0;
    for (let i = 0; i < totalSamples; i++) {
      mono[i] -= mean;
      const a = Math.abs(mono[i]);
      if (a > peak) peak = a;
    }
    const gain = peak > 0.04 && peak < 0.45 ? Math.min(2.2, 0.65 / peak) : 1.0;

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
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, TARGET_SR, true);
    view.setUint32(28, TARGET_SR * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, totalSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < totalSamples; i++) {
      const s = Math.max(-1, Math.min(1, mono[i] * gain));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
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

  async function drainUploadQueue() {
    if (uploading) return;
    uploading = true;
    try {
      while (uploadQueue.length > 0) {
        const item = uploadQueue.shift();
        if (!item || !apiBase) continue;
        if (!speaking) {
          emitState('transcribing', uploadQueue.length > 0 ? `识别中（待识 ${uploadQueue.length} 句）` : '语音识别中...');
        }
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), FETCH_TIMEOUT_MS);
        try {
          const fd = new FormData();
          fd.append('audio', item.blob, 'speech.wav');
          const resp = await fetch(apiBase.replace(/\/$/, '') + '/api/live/asr', {
            method: 'POST',
            body: fd,
            signal: ctrl.signal,
          });
          if (resp.ok) {
            const data = await resp.json();
            const text = (data && data.text ? String(data.text) : '').trim();
            if (text) {
              emitTranscript(text, data.elapsed_ms || 0);
            }
          }
        } catch (err) {
          console.warn('[SzxMicVad] ASR upload notice:', err);
        } finally {
          clearTimeout(timer);
        }
      }
    } finally {
      uploading = false;
      if (running && !speaking) {
        emitState(muted ? 'muted' : 'listening', '');
      }
    }
  }

  function finalizeUtterance() {
    if (!speaking) return;
    speaking = false;
    loudBlocks = 0;
    const chunks = speechChunks;
    const count = speechSampleCount;
    const peak = peakInUtterance;
    const avgRms = rmsBlocksInUtterance > 0 ? rmsSumInUtterance / rmsBlocksInUtterance : 0;
    speechChunks = [];
    speechSampleCount = 0;
    peakInUtterance = 0;
    rmsSumInUtterance = 0;
    rmsBlocksInUtterance = 0;

    if (muted || count < MIN_SPEECH_SAMPLES || peak < 0.032 || avgRms < 0.009 || !apiBase) {
      if (!uploading) {
        emitState(muted ? 'muted' : 'listening', '');
      }
      return;
    }

    const wavBlob = encodeWav16kClean(chunks, count);
    if (uploadQueue.length >= MAX_UPLOAD_QUEUE) {
      uploadQueue.shift();
    }
    uploadQueue.push({ blob: wavBlob, createdAt: Date.now() });
    drainUploadQueue();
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
        try { await audioCtx.resume(); } catch (_) {}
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
        try { await audioCtx.resume(); } catch (_) {}
      }
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);

      // 专业语音预处理滤波链：85Hz 高通去低频噪声 + 7200Hz 低通抗 16kHz 降采样混叠失真！
      hpFilter = audioCtx.createBiquadFilter();
      hpFilter.type = 'highpass';
      hpFilter.frequency.value = 85;
      hpFilter.Q.value = 0.7;

      lpFilter = audioCtx.createBiquadFilter();
      lpFilter.type = 'lowpass';
      lpFilter.frequency.value = 7200;
      lpFilter.Q.value = 0.7;

      procNode = audioCtx.createScriptProcessor(2048, 1, 1);
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;

      const inRate = audioCtx.sampleRate || 48000;
      noiseFloor = 0.008;
      preRoll = new Float32Array(0);
      speechChunks = [];
      speechSampleCount = 0;
      peakInUtterance = 0;
      rmsSumInUtterance = 0;
      rmsBlocksInUtterance = 0;
      speaking = false;
      loudBlocks = 0;
      running = true;

      procNode.onaudioprocess = function (ev) {
        if (!running) return;
        if (muted) {
          speaking = false;
          speechChunks = [];
          speechSampleCount = 0;
          peakInUtterance = 0;
          rmsSumInUtterance = 0;
          rmsBlocksInUtterance = 0;
          loudBlocks = 0;
          return;
        }
        const raw = ev.inputBuffer.getChannelData(0);
        const pcm = downsampleLinear16k(raw, inRate);
        let sumSq = 0;
        let blockPeak = 0;
        for (let i = 0; i < pcm.length; i++) {
          const v = pcm[i];
          sumSq += v * v;
          const a = Math.abs(v);
          if (a > blockPeak) blockPeak = a;
        }
        const rms = Math.sqrt(sumSq / Math.max(1, pcm.length));
        const now = performance.now();
        const threshold = Math.max(0.016, Math.min(0.055, noiseFloor * 2.6));

        if (!speaking) {
          appendPreRoll(pcm);
          if (rms > threshold && blockPeak > 0.030) {
            loudBlocks += 1;
            if (loudBlocks >= 4) {
              speaking = true;
              speechStartAt = now;
              lastVoiceAt = now;
              peakInUtterance = blockPeak;
              rmsSumInUtterance = rms;
              rmsBlocksInUtterance = 1;
              speechChunks = preRoll.length > 0 ? [preRoll, pcm] : [pcm];
              speechSampleCount = preRoll.length + pcm.length;
              preRoll = new Float32Array(0);
              emitState('speaking', '正在聆听说话...');
            }
          } else {
            loudBlocks = 0;
            noiseFloor = Math.max(0.005, Math.min(0.024, noiseFloor * 0.95 + rms * 0.05));
          }
        } else {
          speechChunks.push(pcm);
          speechSampleCount += pcm.length;
          if (blockPeak > peakInUtterance) peakInUtterance = blockPeak;
          rmsSumInUtterance += rms;
          rmsBlocksInUtterance += 1;
          if (rms > threshold * 0.70) {
            lastVoiceAt = now;
          }
          if (now - lastVoiceAt >= SILENCE_END_MS || now - speechStartAt >= MAX_SPEECH_MS) {
            finalizeUtterance();
          }
        }
      };

      sourceNode.connect(hpFilter);
      hpFilter.connect(lpFilter);
      lpFilter.connect(procNode);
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
    peakInUtterance = 0;
    rmsSumInUtterance = 0;
    rmsBlocksInUtterance = 0;
    preRoll = new Float32Array(0);
    if (speechRec) {
      try { speechRec.stop(); } catch (_) {}
      speechRec = null;
    }
    try { if (procNode) procNode.disconnect(); } catch (_) {}
    try { if (lpFilter) lpFilter.disconnect(); } catch (_) {}
    try { if (hpFilter) hpFilter.disconnect(); } catch (_) {}
    try { if (sourceNode) sourceNode.disconnect(); } catch (_) {}
    try { if (muteGain) muteGain.disconnect(); } catch (_) {}
    try {
      if (mediaStream) {
        mediaStream.getTracks().forEach(function (t) { t.stop(); });
      }
    } catch (_) {}
    try { if (audioCtx) audioCtx.close(); } catch (_) {}
    procNode = null;
    lpFilter = null;
    hpFilter = null;
    sourceNode = null;
    muteGain = null;
    mediaStream = null;
    audioCtx = null;
    emitState('stopped', '已暂停收音');
  }

  function setMuted(val) {
    muted = !!val;
    if (muted) {
      speaking = false;
      speechChunks = [];
      speechSampleCount = 0;
      peakInUtterance = 0;
      rmsSumInUtterance = 0;
      rmsBlocksInUtterance = 0;
      loudBlocks = 0;
      emitState('muted', '播报防回声中');
    } else if (running && !uploading) {
      emitState('listening', '');
    }
  }

  function flushNow() {
    if (speaking) {
      finalizeUtterance();
    }
  }

  window.SzxMicVad = {
    start: start,
    stop: stop,
    setMuted: setMuted,
    flushNow: flushNow,
    isRunning: function () { return running; },
  };
})();
