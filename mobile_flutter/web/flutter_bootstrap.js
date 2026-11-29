{{flutter_js}}
{{flutter_build_config}}

// 强制从本站同源 /canvaskit/ 加载渲染引擎，彻底杜绝国内访问 gstatic.com 超时白屏！
_flutter.loader.load({
  config: {
    canvasKitBaseUrl: "canvaskit/"
  },
  onEntrypointLoaded: async function (engineInitializer) {
    if (window.__szxSetProgress) {
      window.__szxSetProgress(80, "正在初始化本地手语渲染引擎...");
    }
    const appRunner = await engineInitializer.initializeEngine({
      canvasKitBaseUrl: "canvaskit/"
    });
    if (window.__szxSetProgress) {
      window.__szxSetProgress(92, "正在准备中文界面与手语主播...");
    }
    await appRunner.runApp();
    if (document.fonts && document.fonts.ready) {
      await Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 4500))]);
    }
    if (window.__szxHideSplash) {
      window.__szxHideSplash();
    }
  }
});
