<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# S91: GLM HIP Stub

SLAM and 3D graphics projects (e.g. pyslam, Gaussian Splatting kernels) include `glm/glm.hpp` for
vector/matrix math. GLM uses `__host__`/`__device__` qualifiers but its upstream headers reference
CUDA-only symbols on some paths. Copy this stub to shadow the upstream header under HIP.

## Deployment

Copy the header source from the **Header source** section below into your project's include tree:

```bash
mkdir -p /your/project/include/glm
# Paste the header source block below into this file:
vim /your/project/include/glm/glm.hpp
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

## Supported types

| Type | Description |
|---|---|
| `glm::vec2/3/4` | Float vector types with full arithmetic operators |
| `glm::ivec2/3` | Integer vector types |
| `glm::mat3/4` | Column-major matrix types |
| `glm::quat` | Quaternion (w, x, y, z) |
| `dot`, `cross`, `normalize`, `length` | Common math operations |
| `clamp`, `mix`, `transpose` | Additional utilities |

## Header source

```cpp
#pragma once
// GLM (OpenGL Mathematics) HIP-compatible stubs

#include <hip/hip_runtime.h>
#include <cmath>

namespace glm {

struct vec2 {
    float x, y;
    __device__ __host__ vec2() : x(0), y(0) {}
    __device__ __host__ vec2(float s) : x(s), y(s) {}
    __device__ __host__ vec2(float x_, float y_) : x(x_), y(y_) {}
    __device__ __host__ vec2 operator+(const vec2& o) const { return vec2(x+o.x, y+o.y); }
    __device__ __host__ vec2 operator-(const vec2& o) const { return vec2(x-o.x, y-o.y); }
    __device__ __host__ vec2 operator*(float s) const { return vec2(x*s, y*s); }
    __device__ __host__ vec2 operator/(float s) const { return vec2(x/s, y/s); }
    __device__ __host__ vec2& operator+=(const vec2& o) { x+=o.x; y+=o.y; return *this; }
    __device__ __host__ vec2& operator-=(const vec2& o) { x-=o.x; y-=o.y; return *this; }
    __device__ __host__ vec2& operator*=(float s) { x*=s; y*=s; return *this; }
    __device__ __host__ float& operator[](int i) { return (&x)[i]; }
    __device__ __host__ const float& operator[](int i) const { return (&x)[i]; }
};

struct vec3 {
    float x, y, z;
    __device__ __host__ vec3() : x(0), y(0), z(0) {}
    __device__ __host__ vec3(float s) : x(s), y(s), z(s) {}
    __device__ __host__ vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    __device__ __host__ vec3(const vec2& v, float z_) : x(v.x), y(v.y), z(z_) {}
    __device__ __host__ vec3 operator+(const vec3& o) const { return vec3(x+o.x, y+o.y, z+o.z); }
    __device__ __host__ vec3 operator-(const vec3& o) const { return vec3(x-o.x, y-o.y, z-o.z); }
    __device__ __host__ vec3 operator*(float s) const { return vec3(x*s, y*s, z*s); }
    __device__ __host__ vec3 operator*(const vec3& o) const { return vec3(x*o.x, y*o.y, z*o.z); }
    __device__ __host__ vec3 operator/(float s) const { return vec3(x/s, y/s, z/s); }
    __device__ __host__ vec3 operator-() const { return vec3(-x, -y, -z); }
    __device__ __host__ vec3& operator+=(const vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
    __device__ __host__ vec3& operator-=(const vec3& o) { x-=o.x; y-=o.y; z-=o.z; return *this; }
    __device__ __host__ vec3& operator*=(float s) { x*=s; y*=s; z*=s; return *this; }
    __device__ __host__ float& operator[](int i) { return (&x)[i]; }
    __device__ __host__ const float& operator[](int i) const { return (&x)[i]; }
};

struct vec4 {
    float x, y, z, w;
    __device__ __host__ vec4() : x(0), y(0), z(0), w(0) {}
    __device__ __host__ vec4(float s) : x(s), y(s), z(s), w(s) {}
    __device__ __host__ vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    __device__ __host__ vec4(const vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    __device__ __host__ vec4 operator+(const vec4& o) const { return vec4(x+o.x, y+o.y, z+o.z, w+o.w); }
    __device__ __host__ vec4 operator-(const vec4& o) const { return vec4(x-o.x, y-o.y, z-o.z, w-o.w); }
    __device__ __host__ vec4 operator*(float s) const { return vec4(x*s, y*s, z*s, w*s); }
    __device__ __host__ vec4 operator/(float s) const { return vec4(x/s, y/s, z/s, w/s); }
    __device__ __host__ vec4& operator+=(const vec4& o) { x+=o.x; y+=o.y; z+=o.z; w+=o.w; return *this; }
    __device__ __host__ float& operator[](int i) { return (&x)[i]; }
    __device__ __host__ const float& operator[](int i) const { return (&x)[i]; }
};

struct ivec2 {
    int x, y;
    __device__ __host__ ivec2() : x(0), y(0) {}
    __device__ __host__ ivec2(int s) : x(s), y(s) {}
    __device__ __host__ ivec2(int x_, int y_) : x(x_), y(y_) {}
};

struct ivec3 {
    int x, y, z;
    __device__ __host__ ivec3() : x(0), y(0), z(0) {}
    __device__ __host__ ivec3(int s) : x(s), y(s), z(s) {}
    __device__ __host__ ivec3(int x_, int y_, int z_) : x(x_), y(y_), z(z_) {}
};

struct mat3 {
    vec3 cols[3];
    __device__ __host__ mat3() {}
    __device__ __host__ mat3(float s) {
        cols[0]=vec3(s,0,0); cols[1]=vec3(0,s,0); cols[2]=vec3(0,0,s);
    }
    __device__ __host__ mat3(const vec3& c0, const vec3& c1, const vec3& c2) {
        cols[0]=c0; cols[1]=c1; cols[2]=c2;
    }
    __device__ __host__ vec3& operator[](int i) { return cols[i]; }
    __device__ __host__ const vec3& operator[](int i) const { return cols[i]; }
    __device__ __host__ vec3 operator*(const vec3& v) const {
        return vec3(cols[0].x*v.x+cols[1].x*v.y+cols[2].x*v.z,
                    cols[0].y*v.x+cols[1].y*v.y+cols[2].y*v.z,
                    cols[0].z*v.x+cols[1].z*v.y+cols[2].z*v.z);
    }
};

struct mat4 {
    vec4 cols[4];
    __device__ __host__ mat4() {}
    __device__ __host__ mat4(float s) {
        cols[0]=vec4(s,0,0,0); cols[1]=vec4(0,s,0,0);
        cols[2]=vec4(0,0,s,0); cols[3]=vec4(0,0,0,s);
    }
    __device__ __host__ vec4& operator[](int i) { return cols[i]; }
    __device__ __host__ const vec4& operator[](int i) const { return cols[i]; }
    __device__ __host__ vec4 operator*(const vec4& v) const {
        return vec4(cols[0].x*v.x+cols[1].x*v.y+cols[2].x*v.z+cols[3].x*v.w,
                    cols[0].y*v.x+cols[1].y*v.y+cols[2].y*v.z+cols[3].y*v.w,
                    cols[0].z*v.x+cols[1].z*v.y+cols[2].z*v.z+cols[3].z*v.w,
                    cols[0].w*v.x+cols[1].w*v.y+cols[2].w*v.z+cols[3].w*v.w);
    }
};

struct quat {
    float x, y, z, w;
    __device__ __host__ quat() : x(0), y(0), z(0), w(1) {}
    __device__ __host__ quat(float w_, float x_, float y_, float z_) : x(x_), y(y_), z(z_), w(w_) {}
    __device__ __host__ quat(float w_, const vec3& v) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

__device__ __host__ inline float dot(const vec2& a, const vec2& b) { return a.x*b.x+a.y*b.y; }
__device__ __host__ inline float dot(const vec3& a, const vec3& b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ __host__ inline float dot(const vec4& a, const vec4& b) { return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }
__device__ __host__ inline vec3 cross(const vec3& a, const vec3& b) {
    return vec3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ __host__ inline float length(const vec2& v) { return sqrtf(dot(v,v)); }
__device__ __host__ inline float length(const vec3& v) { return sqrtf(dot(v,v)); }
__device__ __host__ inline float length(const vec4& v) { return sqrtf(dot(v,v)); }
__device__ __host__ inline vec2 normalize(const vec2& v) { float l=length(v); return l>0?v/l:vec2(0); }
__device__ __host__ inline vec3 normalize(const vec3& v) { float l=length(v); return l>0?v/l:vec3(0); }
__device__ __host__ inline vec4 normalize(const vec4& v) { float l=length(v); return l>0?v/l:vec4(0); }
__device__ __host__ inline float clamp(float x, float mn, float mx) { return fminf(fmaxf(x,mn),mx); }
__device__ __host__ inline vec3 clamp(const vec3& v, float mn, float mx) {
    return vec3(clamp(v.x,mn,mx), clamp(v.y,mn,mx), clamp(v.z,mn,mx));
}
__device__ __host__ inline float mix(float a, float b, float t) { return a+t*(b-a); }
__device__ __host__ inline vec3 mix(const vec3& a, const vec3& b, float t) { return a+(b-a)*t; }
__device__ __host__ inline mat3 transpose(const mat3& m) {
    return mat3(vec3(m[0].x,m[1].x,m[2].x), vec3(m[0].y,m[1].y,m[2].y), vec3(m[0].z,m[1].z,m[2].z));
}
__device__ __host__ inline vec3 operator*(float s, const vec3& v) { return v*s; }
__device__ __host__ inline vec4 operator*(float s, const vec4& v) { return v*s; }

} // namespace glm
```

## Known limitations

- No `glm::perspective`, `glm::lookAt`, or `glm::rotate` — add project-specific matrix builders as needed.
- `mat4` inverse not implemented.
- Covers the GLM subset used by SLAM projects (pyslam, 3DGS kernels); not a full GLM replacement.
