#version 450
// The vertices the extended dynamic state test draws, by push constant mode:
//   0: one triangle that covers the whole target (clockwise on the screen);
//   1: one point at `point`;
//   2: a quad's four corners (vertex 0..3; any index past them is vertex 0), as a strip or a list.
layout(push_constant) uniform Constants {
    vec4 color;
    vec2 point;
    float z;
    int mode;
} pc;

void main() {
    gl_PointSize = 1.0;
    int i = gl_VertexIndex;
    if (pc.mode == 0) {
        vec2 p = vec2(float((i << 1) & 2), float(i & 2));
        gl_Position = vec4(p * 2.0 - 1.0, pc.z, 1.0);
    } else if (pc.mode == 1) {
        gl_Position = vec4(pc.point, pc.z, 1.0);
    } else {
        vec2 q[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
        gl_Position = vec4(i > 3 ? q[0] : q[i], pc.z, 1.0);
    }
}
