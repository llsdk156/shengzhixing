// MobileRealisticSkin.hlsl
// URP 移动端低开销次表面散射（Wrapped Diffuse + Subsurface Rim）皮肤光照自定义函数，
// 用于在 Unity URP Shader Graph 的 Custom Function 节点中渲染写实温润的手部与面部皮肤。

void MobileSkinSSS_float(
    float3 NormalWS,
    float3 LightDirWS,
    float3 ViewDirWS,
    float3 Albedo,
    float3 SubsurfaceColor,
    float WrapStrength,
    out float3 OutColor)
{
    float ndotl = dot(normalize(NormalWS), normalize(LightDirWS));
    float wrappedDiffuse = saturate((ndotl + WrapStrength) / (1.0 + WrapStrength));

    // 模拟耳廓与手指边缘在柔和棚拍光下的暖色透光
    float scatterBand = saturate(1.0 - abs(ndotl)) * WrapStrength;
    float rim = pow(1.0 - saturate(dot(normalize(NormalWS), normalize(ViewDirWS))), 3.0) * 0.18;

    float3 sssTint = SubsurfaceColor * (scatterBand * 0.35 + rim);
    OutColor = Albedo * wrappedDiffuse + sssTint;
}
