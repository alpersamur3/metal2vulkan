; Synthetic Flocon-sized vertex and fragment tables (no Apple shader code).
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@vt = internal addrspace(2) constant { [49151 x i32], i32 } { [49151 x i32] zeroinitializer, i32 67305985 }, align 4
@ft = internal addrspace(2) constant { [49152 x i32], i32 } { [49152 x i32] zeroinitializer, i32 134678021 }, align 4

define <4 x float> @blob_vertex(i32 %vid) {
entry:
  %k = mul i32 %vid, 3
  %b = getelementptr inbounds i8, ptr addrspace(2) @vt, i32 %k
  %byte = load i8, ptr addrspace(2) %b, align 1
  %z = zext i8 %byte to i32
  %f = uitofp i32 %z to float
  %v = insertelement <4 x float> <float poison, float 0.0, float 0.0, float 1.0>, float %f, i64 0
  ret <4 x float> %v
}

define <4 x float> @blob_fragment(<4 x float> %pos) {
entry:
  %x = extractelement <4 x float> %pos, i64 0
  %xi = fptoui float %x to i32
  %k = mul i32 %xi, 7
  %b = getelementptr inbounds i8, ptr addrspace(2) @ft, i32 %k
  %byte = load i8, ptr addrspace(2) %b, align 1
  %z = zext i8 %byte to i32
  %f = uitofp i32 %z to float
  %v = insertelement <4 x float> <float poison, float 0.0, float 0.0, float 1.0>, float %f, i64 0
  ret <4 x float> %v
}

!air.vertex = !{!0}
!air.fragment = !{!5}
!0 = !{ptr @blob_vertex, !1, !3}
!1 = !{!2}
!2 = !{!"air.position", !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!5 = !{ptr @blob_fragment, !6, !8}
!6 = !{!7}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!8 = !{!9}
!9 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
