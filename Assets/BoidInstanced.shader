Shader "Custom/BoidInstanced"
{
    Properties
    {
        _Color ("Air Color", Color) = (0.2, 0.7, 1.0, 1.0)
        _GroundColor ("Ground Color", Color) = (0.95, 0.65, 0.25, 1.0)
        _Scale ("Bird Scale", Float) = 0.35
        _FlapSpeed ("Wing Flap Speed", Float) = 14.0
        _FlapAmp ("Wing Flap Amplitude", Float) = 0.45
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"

            struct Boid
            {
                float3 position;
                float pad0;
                float3 velocity;
                float pad1;
            };

            StructuredBuffer<Boid> _BoidsBuffer;

            fixed4 _Color;
            fixed4 _GroundColor;
            float _Scale;
            float _FlapSpeed;
            float _FlapAmp;
            float _IsGroundMode;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float3 worldNormal : TEXCOORD0;
                float speedNorm : TEXCOORD1;
            };

            v2f vert(appdata v, uint instanceID : SV_InstanceID)
            {
                v2f o;
                Boid b = _BoidsBuffer[instanceID];

                float speed = length(b.velocity);
                float3 forward = (speed > 0.001) ? (b.velocity / speed) : float3(0, 0, 1);
                float3 upRef = (abs(forward.y) > 0.99) ? float3(1, 0, 0) : float3(0, 1, 0);
                float3 right = normalize(cross(upRef, forward));
                float3 up = cross(forward, right);

                float3 localPos = v.vertex.xyz;

                if (_IsGroundMode < 0.5)
                {
                    // Aerial wing flap
                    float flap = sin(_Time.y * _FlapSpeed + instanceID * 0.37) * _FlapAmp * abs(localPos.x);
                    localPos.y += flap;
                }
                else
                {
                    // Ground mode: tuck wings & animate rapid bounding/scurrying gait
                    float stride = _Time.y * 22.0 + instanceID * 0.73;
                    localPos.x *= 0.55;
                    localPos.y += abs(sin(stride)) * 0.24;
                    localPos.x += cos(stride) * 0.08;
                }

                localPos *= _Scale;

                float3 worldPos = b.position + right * localPos.x + up * localPos.y + forward * localPos.z;
                o.pos = mul(UNITY_MATRIX_VP, float4(worldPos, 1.0));
                o.worldNormal = normalize(right * v.normal.x + up * v.normal.y + forward * v.normal.z);
                o.speedNorm = saturate(speed / 10.0);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 lightDir = normalize(float3(0.4, 0.8, 0.3));
                float ndotl = saturate(dot(i.worldNormal, lightDir)) * 0.75 + 0.25;
                fixed3 baseCol = lerp(_Color.rgb, _GroundColor.rgb, step(0.5, _IsGroundMode));
                fixed3 tint = lerp(baseCol, fixed3(1.0, 0.95, 0.85), i.speedNorm * 0.3);
                return fixed4(tint * ndotl, 1.0);
            }
            ENDCG
        }
    }
}