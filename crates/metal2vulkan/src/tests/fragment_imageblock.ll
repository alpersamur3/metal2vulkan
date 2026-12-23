source_filename = "fragment_imageblock"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"

%struct.Stack = type { <4 x half>, <4 x half>, <4 x half>, <4 x i8>, i16 }

define <{ half, %struct.Stack }> @clear_stack() {
  ret <{ half, %struct.Stack }> <{ half 0xH3800, %struct.Stack { <4 x half> <half 0xH3C00, half 0xH3C00, half undef, half undef>, <4 x half> undef, <4 x half> <half 0xH0000, half undef, half undef, half undef>, <4 x i8> <i8 0, i8 undef, i8 undef, i8 9>, i16 100 } }>
}

define <{ half, %struct.Stack }> @add_breaker(<4 x float> %pos, <4 x float> %color, %struct.Stack %s) {
  %r.f = extractelement <4 x float> %color, i64 0
  %g.f = extractelement <4 x float> %color, i64 1
  %b.f = extractelement <4 x float> %color, i64 2
  %r = fptrunc float %r.f to half
  %g = fptrunc float %g.f to half
  %b = fptrunc float %b.f to half
  %mind = extractvalue %struct.Stack %s, 0
  %maxd = extractvalue %struct.Stack %s, 1
  %infl = extractvalue %struct.Stack %s, 2
  %level = extractvalue %struct.Stack %s, 3
  %dlevel = extractvalue %struct.Stack %s, 4
  %i0 = extractelement <4 x half> %infl, i64 0
  %sum = fadd half %i0, %r
  %infl1 = insertelement <4 x half> %infl, half %sum, i64 0
  %m1 = extractelement <4 x half> %mind, i64 1
  %lt = fcmp olt half %g, %m1
  %least = select i1 %lt, half %g, half %m1
  %mind1 = insertelement <4 x half> %mind, half %least, i64 1
  %m2 = extractelement <4 x half> %maxd, i64 2
  %gt = fcmp ogt half %g, %m2
  %most = select i1 %gt, half %g, half %m2
  %maxd1 = insertelement <4 x half> %maxd, half %most, i64 2
  %l0 = extractelement <4 x i8> %level, i64 0
  %l1 = add i8 %l0, 1
  %level1 = insertelement <4 x i8> %level, i8 %l1, i64 0
  %level2 = insertelement <4 x i8> %level1, i8 %l0, i64 2
  %dlevel1 = add i16 %dlevel, 5
  %s0 = insertvalue %struct.Stack poison, <4 x half> %mind1, 0
  %s1 = insertvalue %struct.Stack %s0, <4 x half> %maxd1, 1
  %s2 = insertvalue %struct.Stack %s1, <4 x half> %infl1, 2
  %s3 = insertvalue %struct.Stack %s2, <4 x i8> %level2, 3
  %s4 = insertvalue %struct.Stack %s3, i16 %dlevel1, 4
  %o0 = insertvalue <{ half, %struct.Stack }> undef, half %b, 0
  %o1 = insertvalue <{ half, %struct.Stack }> %o0, %struct.Stack %s4, 1
  ret <{ half, %struct.Stack }> %o1
}

define void @store_stack(<4 x float> %pos, %struct.Stack %s, ptr addrspace(1) %layers) {
  %x.f = extractelement <4 x float> %pos, i64 0
  %y.f = extractelement <4 x float> %pos, i64 1
  %x = fptoui float %x.f to i16
  %y = fptoui float %y.f to i16
  %c0 = insertelement <2 x i16> undef, i16 %x, i64 0
  %c = insertelement <2 x i16> %c0, i16 %y, i64 1
  %mind = extractvalue %struct.Stack %s, 0
  %maxd = extractvalue %struct.Stack %s, 1
  %infl = extractvalue %struct.Stack %s, 2
  %level = extractvalue %struct.Stack %s, 3
  %dlevel = extractvalue %struct.Stack %s, 4
  %a0 = extractelement <4 x half> %infl, i64 0
  %a1 = extractelement <4 x half> %mind, i64 1
  %a2 = extractelement <4 x half> %maxd, i64 2
  %a3 = extractelement <4 x half> %mind, i64 0
  %v0 = insertelement <4 x half> undef, half %a0, i64 0
  %v1 = insertelement <4 x half> %v0, half %a1, i64 1
  %v2 = insertelement <4 x half> %v1, half %a2, i64 2
  %v3 = insertelement <4 x half> %v2, half %a3, i64 3
  tail call void @air.write_texture_2d_array.i16.v4f16(ptr addrspace(1) %layers, <2 x i16> %c, i16 0, <4 x half> %v3, i16 0, i32 2)
  %l0 = extractelement <4 x i8> %level, i64 0
  %l2 = extractelement <4 x i8> %level, i64 2
  %l3 = extractelement <4 x i8> %level, i64 3
  %b0 = uitofp i8 %l0 to half
  %b1 = uitofp i8 %l2 to half
  %b2 = uitofp i8 %l3 to half
  %b3 = uitofp i16 %dlevel to half
  %w0 = insertelement <4 x half> undef, half %b0, i64 0
  %w1 = insertelement <4 x half> %w0, half %b1, i64 1
  %w2 = insertelement <4 x half> %w1, half %b2, i64 2
  %w3 = insertelement <4 x half> %w2, half %b3, i64 3
  tail call void @air.write_texture_2d_array.i16.v4f16(ptr addrspace(1) %layers, <2 x i16> %c, i16 1, <4 x half> %w3, i16 0, i32 2)
  ret void
}

define half @show_stack(<4 x float> %pos, %struct.Stack %s) {
  %infl = extractvalue %struct.Stack %s, 2
  %a = extractelement <4 x half> %infl, i64 0
  ret half %a
}

declare void @air.write_texture_2d_array.i16.v4f16(ptr addrspace(1), <2 x i16>, i16, <4 x half>, i16, i32)

!air.fragment = !{!0, !1, !2, !14}
!air.version = !{!30}
!air.language_version = !{!31}

!0 = !{ptr @clear_stack, !3, !4}
!1 = !{ptr @add_breaker, !3, !5}
!2 = !{ptr @store_stack, !4, !6}
!3 = !{!7, !8}
!4 = !{}
!5 = !{!9, !10, !11}
!6 = !{!9, !12, !13}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.raster_order_group", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"depth"}
!8 = !{!"air.imageblock_data", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !20, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Stack", !"air.arg_name", !"stack"}
!9 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!10 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!11 = !{i32 2, !"air.imageblock_data", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !20, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Stack", !"air.arg_name", !"s"}
!12 = !{i32 1, !"air.imageblock_data", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !20, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Stack", !"air.arg_name", !"s"}
!13 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<half, write>", !"air.arg_name", !"layers"}
!14 = !{ptr @show_stack, !15, !16}
!15 = !{!17}
!16 = !{!9, !12}
!17 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half", !"air.arg_name", !"shown"}
!20 = !{i32 0, i32 8, i32 0, !"half4", !"minDepth", !"air.raster_order_group", i32 0, i32 8, i32 8, i32 0, !"half4", !"maxDepth", !"air.raster_order_group", i32 0, i32 16, i32 8, i32 0, !"half4", !"influence", !"air.raster_order_group", i32 0, i32 24, i32 4, i32 0, !"uchar4", !"level", !"air.raster_order_group", i32 0, i32 28, i32 2, i32 0, !"ushort", !"depthLevel", !"air.raster_order_group", i32 0}
!30 = !{i32 2, i32 7, i32 0}
!31 = !{!"Metal", i32 3, i32 2, i32 0}
