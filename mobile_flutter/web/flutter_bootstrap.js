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
      window.__szxSetProgress(95, "即将进入声之形...");
    }
    await appRunner.runApp();
    if (window.__szxHideSplash) {
      window.__szxHideSplash();
    }
  }
});
