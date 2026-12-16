#version 450
layout(push_constant) uniform Constants {
    vec4 color;
    vec2 point;
    float z;
    int mode;
} pc;
layout(location = 0) out vec4 color;
void main() {
    color = pc.color;
}
