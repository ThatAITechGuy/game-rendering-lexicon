#!/usr/bin/env python3
"""
Live Headless-Chrome Three.js & GLB Geometry + Multi-Angle Render Extractor
plus Multi-Source Real-Reference Collector.

Pure Python 3 standard library only. Zero hardcoded user paths.
Supports:
  1. Ephemeral local ThreadingHTTPServer with in-memory non-invasive Three.js
     WebGLRenderer.prototype.render proxy (never mutates files on disk).
  2. Pure-stdlib RFC 6455 Chrome DevTools Protocol (CDP) driver with ANGLE Metal
     primary, SwiftShader fallback, and graceful offline static fallback when
     Chrome is unavailable.
  3. Live extraction of Three.js scene graph, submesh bounding boxes, vertex &
     triangle totals, material PBR channels, camera optics, pairwise AABB
     overlaps, WebGL2 draw-call metrics, and multi-angle/multi-preset PNGs.
  4. Multi-Source Reference Collector unifying explicit local photos/videos,
     cached NASA/Wikimedia real-photo setpoints (~/.cache/teleion-photo-setpoints),
     Capstone master plates & remixes, rendered Capstone MP4 videos, and local
     GLTF/GLB 3D models.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = Path(__file__).resolve().parent

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("model/gltf+json", ".gltf")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("application/octet-stream", ".hdr")
mimetypes.add_type("application/octet-stream", ".bin")
mimetypes.add_type("application/wasm", ".wasm")


# ---------------------------------------------------------------------------
# In-Memory Three.js & WebGL2 Non-Invasive Introspection Scripts
# ---------------------------------------------------------------------------

NEW_DOCUMENT_GL_HOOK_JS = r"""
(() => {
  if (window.__METROLOGY_BOOT_HOOKED__) return;
  window.__METROLOGY_BOOT_HOOKED__ = true;

  const glStats = (window.__METROLOGY_GL_STATS__ = {
    contexts: 0,
    renderer: "",
    vendor: "",
    version: "",
    drawCalls: 0,
    triangles: 0,
    instancedDraws: 0,
    lastFrameDraws: 0,
    lastFrameTriangles: 0,
    viewport: [0, 0, 0, 0],
    canvasWidth: 0,
    canvasHeight: 0,
  });

  function triCount(mode, count) {
    if (mode === 4) return Math.floor(count / 3); // TRIANGLES
    if (mode === 5 || mode === 6) return Math.max(0, count - 2); // STRIP / FAN
    return 0;
  }

  function wrapGL(gl) {
    if (!gl || gl.__metrologyWrapped) return gl;
    gl.__metrologyWrapped = true;
    glStats.contexts++;
    try {
      glStats.version = String(gl.getParameter(gl.VERSION) || "");
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      if (dbg) {
        glStats.renderer = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "");
        glStats.vendor = String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) || "");
      } else {
        glStats.renderer = String(gl.getParameter(gl.RENDERER) || "");
        glStats.vendor = String(gl.getParameter(gl.VENDOR) || "");
      }
    } catch (_) {}

    const origClear = gl.clear.bind(gl);
    gl.clear = function (mask) {
      if (glStats.lastFrameDraws > 0) {
        glStats.drawCalls = glStats.lastFrameDraws;
        glStats.triangles = glStats.lastFrameTriangles;
      }
      glStats.lastFrameDraws = 0;
      glStats.lastFrameTriangles = 0;
      if (gl.canvas) {
        glStats.canvasWidth = gl.canvas.width || 0;
        glStats.canvasHeight = gl.canvas.height || 0;
      }
      return origClear(mask);
    };

    const origViewport = gl.viewport.bind(gl);
    gl.viewport = function (x, y, w, h) {
      glStats.viewport = [x, y, w, h];
      return origViewport(x, y, w, h);
    };

    if (typeof gl.drawElements === "function") {
      const origDE = gl.drawElements.bind(gl);
      gl.drawElements = function (mode, count, type, offset) {
        glStats.lastFrameDraws++;
        glStats.lastFrameTriangles += triCount(mode, count);
        return origDE(mode, count, type, offset);
      };
    }
    if (typeof gl.drawArrays === "function") {
      const origDA = gl.drawArrays.bind(gl);
      gl.drawArrays = function (mode, first, count) {
        glStats.lastFrameDraws++;
        glStats.lastFrameTriangles += triCount(mode, count);
        return origDA(mode, first, count);
      };
    }
    if (typeof gl.drawElementsInstanced === "function") {
      const origDEI = gl.drawElementsInstanced.bind(gl);
      gl.drawElementsInstanced = function (mode, count, type, offset, primcount) {
        glStats.lastFrameDraws++;
        glStats.instancedDraws++;
        glStats.lastFrameTriangles += triCount(mode, count) * Math.max(1, primcount || 1);
        return origDEI(mode, count, type, offset, primcount);
      };
    }
    if (typeof gl.drawArraysInstanced === "function") {
      const origDAI = gl.drawArraysInstanced.bind(gl);
      gl.drawArraysInstanced = function (mode, first, count, primcount) {
        glStats.lastFrameDraws++;
        glStats.instancedDraws++;
        glStats.lastFrameTriangles += triCount(mode, count) * Math.max(1, primcount || 1);
        return origDAI(mode, first, count, primcount);
      };
    }
    return gl;
  }

  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, attrs) {
    const opts = Object.assign({}, attrs || {});
    if (type === "webgl2" || type === "webgl" || type === "experimental-webgl") {
      opts.preserveDrawingBuffer = true;
    }
    const ctx = origGetContext.call(this, type, opts);
    if (ctx && (type === "webgl2" || type === "webgl" || type === "experimental-webgl")) {
      return wrapGL(ctx);
    }
    return ctx;
  };

  // Classic script-tag Three.js hook (e.g., AdaptiveMesh3D.html using window.THREE)
  let _threeRef = window.THREE;
  function hookClassicThree(T) {
    if (!T || T.__metrologyWrapped) return;
    const st = (window.__METROLOGY_THREE_STATE__ = window.__METROLOGY_THREE_STATE__ || {
      THREE: T,
      renderer: null,
      primaryScene: null,
      primaryCamera: null,
      primaryObjectCount: 0,
      renderCalls: 0,
      lastInfo: null,
    });
    st.THREE = T;
    function wrapInstanceRender(inst) {
      if (!inst || typeof inst.render !== "function" || inst.__metrologyRenderWrapped) return;
      inst.__metrologyRenderWrapped = true;
      const origRender = inst.render.bind(inst);
      inst.render = function (scene, camera) {
        st.renderCalls++;
        const out = origRender(scene, camera);
        try {
          let count = 0;
          if (scene && typeof scene.traverse === "function") {
            scene.traverse((o) => {
              if (o && (o.isMesh || o.isInstancedMesh || o.isPoints || o.isLine)) count++;
            });
          }
          const isPostPass = count <= 1 && camera && camera.isOrthographicCamera;
          if (!isPostPass) {
            st.primaryScene = scene;
            st.primaryCamera = camera;
            st.renderer = inst;
            st.primaryObjectCount = count;
            if (inst.info && inst.info.render) {
              st.lastInfo = {
                calls: inst.info.render.calls || 0,
                triangles: inst.info.render.triangles || 0,
                points: inst.info.render.points || 0,
                lines: inst.info.render.lines || 0,
                geometries: inst.info.memory ? inst.info.memory.geometries || 0 : 0,
                textures: inst.info.memory ? inst.info.memory.textures || 0 : 0,
              };
            }
          }
        } catch (_) {}
        return out;
      };
    }
    function wrapCtor(OrigRenderer) {
      if (!OrigRenderer || OrigRenderer.__metrologyCtorWrapped) return OrigRenderer;
      const Proxied = new Proxy(OrigRenderer, {
        construct(target, args, newTarget) {
          const inst = Reflect.construct(target, args, newTarget);
          wrapInstanceRender(inst);
          return inst;
        },
      });
      Proxied.__metrologyCtorWrapped = true;
      return Proxied;
    }
    T.__metrologyWrapped = true;
    if (T.WebGLRenderer) {
      try { T.WebGLRenderer = wrapCtor(T.WebGLRenderer); } catch (_) {}
    } else {
      let _wr = undefined;
      try {
        Object.defineProperty(T, "WebGLRenderer", {
          configurable: true,
          enumerable: true,
          get() { return _wr; },
          set(v) { _wr = wrapCtor(v); },
        });
      } catch (_) {}
    }
  }

  try {
    Object.defineProperty(window, "THREE", {
      configurable: true,
      enumerable: true,
      get() {
        return _threeRef;
      },
      set(val) {
        _threeRef = val;
        hookClassicThree(val);
      },
    });
  } catch (_) {}
  if (_threeRef) hookClassicThree(_threeRef);
})();
"""


def _build_three_module_proxy_js(target_specifier: str) -> str:
    """Build an in-memory ES module wrapper around Three.js that wraps WebGLRenderer.render."""
    safe_spec = json.dumps(target_specifier)
    return f"""
export * from {safe_spec};
import * as __M3 from {safe_spec};

const __st = (window.__METROLOGY_THREE_STATE__ = window.__METROLOGY_THREE_STATE__ || {{
  THREE: __M3,
  renderer: null,
  primaryScene: null,
  primaryCamera: null,
  primaryObjectCount: 0,
  renderCalls: 0,
  lastInfo: null,
}});
__st.THREE = __M3;

class __MetrologyWebGLRenderer extends __M3.WebGLRenderer {{
  constructor(...args) {{
    super(...args);
    const inst = this;
    const origRender = inst.render.bind(inst);
    inst.render = function (scene, camera) {{
      __st.renderCalls++;
      const result = origRender(scene, camera);
      try {{
        let count = 0;
        if (scene && typeof scene.traverse === "function") {{
          scene.traverse((o) => {{
            if (o && (o.isMesh || o.isInstancedMesh || o.isPoints || o.isLine)) count++;
          }});
        }}
        const isPostPass = count <= 1 && camera && camera.isOrthographicCamera;
        if (!isPostPass) {{
          __st.primaryScene = scene;
          __st.primaryCamera = camera;
          __st.renderer = inst;
          __st.primaryObjectCount = count;
          if (inst.info && inst.info.render) {{
            __st.lastInfo = {{
              calls: inst.info.render.calls || 0,
              triangles: inst.info.render.triangles || 0,
              points: inst.info.render.points || 0,
              lines: inst.info.render.lines || 0,
              geometries: inst.info.memory ? inst.info.memory.geometries || 0 : 0,
              textures: inst.info.memory ? inst.info.memory.textures || 0 : 0,
            }};
          }}
        }}
      }} catch (_) {{}}
      return result;
    }};
  }}
}}

export {{ __MetrologyWebGLRenderer as WebGLRenderer }};
"""


SCENE_EXTRACT_JS = r"""
(() => {
  const st = window.__METROLOGY_THREE_STATE__ || {};
  const glStats = window.__METROLOGY_GL_STATS__ || {};
  const T = st.THREE || window.THREE || null;
  const scene = st.primaryScene || window.scene || (window.__HYPERREAL__ && window.__HYPERREAL__.scene) || null;
  const camera = st.primaryCamera || window.camera || (window.__HYPERREAL__ && window.__HYPERREAL__.camera) || null;
  const canvas = document.querySelector("canvas");
  const rect = canvas ? canvas.getBoundingClientRect() : { width: window.innerWidth, height: window.innerHeight };

  const out = {
    page_title: document.title || "",
    url: window.location.href,
    three_hooked: Boolean(scene),
    render_calls: st.renderCalls || 0,
    viewport: {
      window_width: window.innerWidth,
      window_height: window.innerHeight,
      device_pixel_ratio: window.devicePixelRatio || 1,
      canvas_css_width: Math.round(rect.width || 0),
      canvas_css_height: Math.round(rect.height || 0),
      canvas_pixel_width: canvas ? canvas.width : glStats.canvasWidth || 0,
      canvas_pixel_height: canvas ? canvas.height : glStats.canvasHeight || 0,
    },
    webgl_info: {
      renderer: glStats.renderer || "",
      vendor: glStats.vendor || "",
      version: glStats.version || "",
      draw_calls: (st.lastInfo && st.lastInfo.calls) || glStats.drawCalls || 0,
      rendered_triangles: (st.lastInfo && st.lastInfo.triangles) || glStats.triangles || 0,
      geometries: (st.lastInfo && st.lastInfo.geometries) || 0,
      textures: (st.lastInfo && st.lastInfo.textures) || 0,
      instanced_draws: glStats.instancedDraws || 0,
    },
    camera: null,
    scene_bounds: null,
    total_mesh_count: 0,
    instanced_mesh_count: 0,
    total_vertices: 0,
    total_triangles: 0,
    light_count: 0,
    lights_summary: [],
    submeshes_summary: [],
    pairwise_aabb_overlaps: [],
    hud_metrics: {},
  };

  if (camera) {
    const r2d = 180 / Math.PI;
    out.camera = {
      type: camera.type || "Camera",
      position: camera.position ? [
        Number(camera.position.x.toFixed(4)),
        Number(camera.position.y.toFixed(4)),
        Number(camera.position.z.toFixed(4)),
      ] : null,
      rotation_deg: camera.rotation ? [
        Number((camera.rotation.x * r2d).toFixed(2)),
        Number((camera.rotation.y * r2d).toFixed(2)),
        Number((camera.rotation.z * r2d).toFixed(2)),
      ] : null,
      fov: typeof camera.fov === "number" ? Number(camera.fov.toFixed(2)) : null,
      aspect: typeof camera.aspect === "number" ? Number(camera.aspect.toFixed(4)) : null,
      near: typeof camera.near === "number" ? camera.near : null,
      far: typeof camera.far === "number" ? camera.far : null,
    };
  }

  // Harvest HUD indicators cleanly without touching layout
  ["fps", "tris", "sceneBadge", "sceneName", "worldLabel", "status"].forEach((id) => {
    const el = document.getElementById(id);
    if (el && el.textContent) out.hud_metrics[id] = el.textContent.trim().slice(0, 120);
  });

  if (scene && typeof scene.traverse === "function") {
    try { scene.updateMatrixWorld(true); } catch (_) {}
    let sceneMin = [Infinity, Infinity, Infinity];
    let sceneMax = [-Infinity, -Infinity, -Infinity];
    const boxesForOverlap = [];
    let meshIdx = 0;

    function isEffectivelyVisible(node) {
      let cur = node;
      while (cur) {
        if (cur.visible === false) return false;
        cur = cur.parent;
      }
      return true;
    }

    scene.traverse((obj) => {
      if (!obj) return;
      const effVisible = isEffectivelyVisible(obj);
      if (obj.isLight) {
        if (!effVisible) return;
        out.light_count++;
        if (out.lights_summary.length < 16) {
          out.lights_summary.push({
            name: obj.name || obj.type,
            type: obj.type || "Light",
            intensity: typeof obj.intensity === "number" ? Number(obj.intensity.toFixed(3)) : null,
            color_hex: obj.color && typeof obj.color.getHexString === "function" ? "#" + obj.color.getHexString() : null,
          });
        }
        return;
      }

      if (!(obj.isMesh || obj.isInstancedMesh)) return;
      if (!effVisible) return;
      meshIdx++;
      out.total_mesh_count++;
      if (obj.isInstancedMesh) out.instanced_mesh_count++;

      const geo = obj.geometry;
      const posAttr = geo && geo.attributes && geo.attributes.position;
      const vertsPerInst = posAttr ? posAttr.count : 0;
      let trisPerInst = 0;
      if (geo) {
        if (geo.index) trisPerInst = Math.floor(geo.index.count / 3);
        else if (posAttr) trisPerInst = Math.floor(posAttr.count / 3);
      }
      const instCount = obj.isInstancedMesh ? Math.max(1, obj.count || 1) : 1;
      const verts = vertsPerInst * instCount;
      const tris = trisPerInst * instCount;
      out.total_vertices += verts;
      out.total_triangles += tris;

      let bbox = null;
      if (T && T.Box3 && geo) {
        try {
          if (!geo.boundingBox && typeof geo.computeBoundingBox === "function") {
            geo.computeBoundingBox();
          }
          const b = new T.Box3();
          if (obj.isInstancedMesh && geo.boundingBox) {
            const sampleN = Math.min(instCount, 64);
            const m = new T.Matrix4();
            const tmp = new T.Box3();
            for (let i = 0; i < sampleN; i++) {
              obj.getMatrixAt(i, m);
              tmp.copy(geo.boundingBox).applyMatrix4(m).applyMatrix4(obj.matrixWorld);
              b.union(tmp);
            }
          } else if (geo.boundingBox) {
            b.copy(geo.boundingBox).applyMatrix4(obj.matrixWorld);
          } else {
            b.setFromObject(obj);
          }
          if (isFinite(b.min.x) && isFinite(b.max.x)) {
            const mn = [b.min.x, b.min.y, b.min.z];
            const mx = [b.max.x, b.max.y, b.max.z];
            const sz = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
            const ct = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
            const diag = Math.hypot(sz[0], sz[1], sz[2]);
            // Exclude enormous sky domes (> 150 units) from tight hero scene bounds
            if (diag > 1e-4 && diag < 150.0 && obj.visible) {
              for (let k = 0; k < 3; k++) {
                sceneMin[k] = Math.min(sceneMin[k], mn[k]);
                sceneMax[k] = Math.max(sceneMax[k], mx[k]);
              }
            }
            bbox = {
              min: mn.map((v) => Number(v.toFixed(4))),
              max: mx.map((v) => Number(v.toFixed(4))),
              size: sz.map((v) => Number(v.toFixed(4))),
              center: ct.map((v) => Number(v.toFixed(4))),
              diag: Number(diag.toFixed(4)),
            };
          }
        } catch (_) {}
      }

      const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      const matInfo = mat ? {
        type: mat.type || "Material",
        name: mat.name || "",
        roughness: typeof mat.roughness === "number" ? Number(mat.roughness.toFixed(3)) : null,
        metalness: typeof mat.metalness === "number" ? Number(mat.metalness.toFixed(3)) : null,
        color_hex: mat.color && typeof mat.color.getHexString === "function" ? "#" + mat.color.getHexString() : null,
        has_normal_map: Boolean(mat.normalMap),
        has_roughness_map: Boolean(mat.roughnessMap),
        has_ao_map: Boolean(mat.aoMap),
        transparent: Boolean(mat.transparent),
      } : null;

      const label = obj.name || `${obj.type}_${meshIdx}`;
      if (out.submeshes_summary.length < 128) {
        out.submeshes_summary.push({
          name: label,
          type: obj.type || "Mesh",
          visible: Boolean(obj.visible),
          vertex_count: verts,
          triangle_count: tris,
          instance_count: instCount,
          world_bbox: bbox,
          material: matInfo,
        });
      }

      if (bbox && obj.visible && !obj.isInstancedMesh && bbox.diag > 0.05 && bbox.diag < 40.0) {
        boxesForOverlap.push({ name: label, id: obj.id, parentId: obj.parent ? obj.parent.id : -1, bbox });
      }
    });

    if (isFinite(sceneMin[0]) && isFinite(sceneMax[0])) {
      const sz = [sceneMax[0] - sceneMin[0], sceneMax[1] - sceneMin[1], sceneMax[2] - sceneMin[2]];
      out.scene_bounds = {
        min: sceneMin.map((v) => Number(v.toFixed(4))),
        max: sceneMax.map((v) => Number(v.toFixed(4))),
        width: Number(sz[0].toFixed(4)),
        height: Number(sz[1].toFixed(4)),
        depth: Number(sz[2].toFixed(4)),
        width_height_ratio: sz[1] > 1e-6 ? Number((sz[0] / sz[1]).toFixed(4)) : 0,
        depth_height_ratio: sz[1] > 1e-6 ? Number((sz[2] / sz[1]).toFixed(4)) : 0,
      };
    }

    // Pairwise AABB overlap check on non-sky visible submeshes (capped at 48 meshes)
    const cap = Math.min(boxesForOverlap.length, 48);
    for (let i = 0; i < cap; i++) {
      for (let j = i + 1; j < cap; j++) {
        const A = boxesForOverlap[i];
        const B = boxesForOverlap[j];
        if (A.parentId === B.id || B.parentId === A.id) continue;
        const ox = Math.min(A.bbox.max[0], B.bbox.max[0]) - Math.max(A.bbox.min[0], B.bbox.min[0]);
        const oy = Math.min(A.bbox.max[1], B.bbox.max[1]) - Math.max(A.bbox.min[1], B.bbox.min[1]);
        const oz = Math.min(A.bbox.max[2], B.bbox.max[2]) - Math.max(A.bbox.min[2], B.bbox.min[2]);
        if (ox > 0.01 && oy > 0.01 && oz > 0.01) {
          const pen = Math.min(ox, oy, oz);
          const volOverlap = ox * oy * oz;
          const volA = Math.max(1e-6, A.bbox.size[0] * A.bbox.size[1] * A.bbox.size[2]);
          const volB = Math.max(1e-6, B.bbox.size[0] * B.bbox.size[1] * B.bbox.size[2]);
          const frac = volOverlap / Math.min(volA, volB);
          if (frac > 0.02 && out.pairwise_aabb_overlaps.length < 32) {
            out.pairwise_aabb_overlaps.push({
              mesh_a: A.name,
              mesh_b: B.name,
              min_penetration_axis: Number(pen.toFixed(4)),
              overlap_volume_ratio: Number(frac.toFixed(4)),
            });
          }
        }
      }
    }
  }
  return out;
})();
"""


# ---------------------------------------------------------------------------
# Ephemeral HTTP Server & Pure-Stdlib CDP Client
# ---------------------------------------------------------------------------

def find_chrome_binary() -> Optional[str]:
    """Locate Google Chrome or Chromium without hardcoding user-home paths."""
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_probe_http_server(
    root: Path,
    inject_three_proxy: bool = True,
) -> Tuple[ThreadingHTTPServer, int]:
    """
    Launch an ephemeral local HTTP server rooted at `root`.
    When `inject_three_proxy=True`, rewrites `<script type="importmap">` `"three"`
    entries in-memory only (zero disk writes) to route through `/__metrology_three_proxy__.js`
    so `WebGLRenderer.prototype.render` can be non-invasively observed.
    """
    resolved_root = root.resolve()
    proxy_target_holder: Dict[str, str] = {"target": "./vendor/three.module.js"}
    importmap_re = re.compile(
        r'(<script\s+type=["\']importmap["\'][^>]*>)(.*?)(</script>)',
        re.IGNORECASE | re.DOTALL,
    )

    class ProbeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            req_path = urlparse(self.path).path
            if req_path.endswith("/__metrology_three_proxy__.js") or req_path == "/__metrology_three_proxy__.js":
                payload = _build_three_module_proxy_js(proxy_target_holder["target"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return

            rel = req_path.lstrip("/") or "index.html"
            target = (resolved_root / rel).resolve()
            if not target.is_file() or not target.is_relative_to(resolved_root):
                self.send_error(404)
                return

            mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            data = target.read_bytes()

            if inject_three_proxy and target.suffix.lower() in (".html", ".htm"):
                try:
                    html_text = data.decode("utf-8")

                    def _patch_importmap(match: re.Match[str]) -> str:
                        open_tag, body, close_tag = match.group(1), match.group(2), match.group(3)
                        try:
                            imap = json.loads(body)
                            imports = imap.get("imports", {})
                            if isinstance(imports, dict) and "three" in imports:
                                orig = str(imports["three"])
                                if orig != "./__metrology_three_proxy__.js":
                                    proxy_target_holder["target"] = orig
                                    imports["three"] = "./__metrology_three_proxy__.js"
                                    return open_tag + json.dumps(imap, indent=2) + close_tag
                        except Exception:
                            pass
                        return match.group(0)

                    patched = importmap_re.sub(_patch_importmap, html_text, count=1)
                    data = patched.encode("utf-8")
                    mime = "text/html; charset=utf-8"
                except UnicodeDecodeError:
                    pass

            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ProbeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, int(srv.server_port)


class StdlibCDPClient:
    """Minimal pure-stdlib RFC 6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 45.0) -> None:
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = bytearray()
        self._cmd_id = 0
        self.console_errors: List[str] = []
        self.console_warnings: List[str] = []
        self.exceptions: List[str] = []

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))

        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed prematurely.")
            header += chunk
        head_part, rest = header.split(b"\r\n\r\n", 1)
        if b"101" not in head_part.splitlines()[0]:
            raise RuntimeError(f"WebSocket upgrade failed: {head_part!r}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in head_part:
            raise RuntimeError("Invalid Sec-WebSocket-Accept response.")
        self._buf.extend(rest)

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("WebSocket closed while reading frame.")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _send_pong(self, data: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x8A, 0x80 | len(data)])
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> Dict[str, Any]:
        chunks: List[bytes] = []
        while True:
            b0, b1 = self._recv_exact(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise RuntimeError("WebSocket closed by Chrome.")
            if opcode == 0x9:
                self._send_pong(data)
                continue
            if opcode in (0x1, 0x0):
                chunks.append(data)
                if fin:
                    return json.loads(b"".join(chunks).decode("utf-8"))

    def _handle_event(self, msg: Dict[str, Any]) -> None:
        method = msg.get("method", "")
        params = msg.get("params", {})
        if method == "Runtime.consoleAPICalled":
            ctype = params.get("type", "")
            args = params.get("args", [])
            txt = " ".join(str(a.get("value", a.get("description", ""))) for a in args)
            if ctype == "error":
                self.console_errors.append(txt)
            elif ctype == "warning":
                self.console_warnings.append(txt)
        elif method == "Runtime.exceptionThrown":
            det = params.get("exceptionDetails", {})
            desc = det.get("exception", {}).get("description") or det.get("text", "Unknown JS exception")
            self.exceptions.append(str(desc))

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._cmd_id += 1
        cid = self._cmd_id
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_message()
            if "id" in msg:
                if msg["id"] == cid:
                    if "error" in msg:
                        raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                    return msg.get("result", {})
            else:
                self._handle_event(msg)

    def evaluate(self, expression: str, await_promise: bool = False) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in res:
            desc = res["exceptionDetails"].get("exception", {}).get("description") or res["exceptionDetails"].get("text")
            self.exceptions.append(str(desc))
            raise RuntimeError(f"JS evaluation error: {desc}")
        return res.get("result", {}).get("value")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Offline Static Fallback Analyzer (when Chrome is absent or blocked)
# ---------------------------------------------------------------------------

def _offline_static_studio_probe(
    html_path: Path,
    captures: Sequence[Dict[str, Any]],
    viewport: Tuple[int, int],
    reason: str,
) -> Dict[str, Any]:
    text = html_path.read_text(encoding="utf-8", errors="replace") if html_path.is_file() else ""
    title_m = re.search(r"<title>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
    title = title_m.group(1).strip() if title_m else html_path.name
    mesh_ctors = re.findall(r"new\s+THREE\.(?:Instanced)?Mesh\b", text)
    geom_ctors = re.findall(r"new\s+THREE\.([A-Za-z0-9_]+Geometry)\b", text)
    presets = re.findall(r"([a-zA-Z0-9_]+)\s*:\s*\{\s*sceneIdx\s*:", text)

    results = []
    for cap in captures:
        name = str(cap.get("name", "default"))
        results.append({
            "scene_name": name,
            "query": str(cap.get("query", "")),
            "mode": "offline_fallback",
            "fallback_reason": reason,
            "viewport": {"window_width": viewport[0], "window_height": viewport[1]},
            "render_png_path": None,
            "page_title": title,
            "total_mesh_count": len(mesh_ctors),
            "declared_geometry_types": sorted(set(geom_ctors)),
            "declared_presets": presets,
            "submeshes_summary": [
                {"name": f"static_{g}_{idx}", "type": g, "visible": True}
                for idx, g in enumerate(geom_ctors[:24])
            ],
            "pairwise_aabb_overlaps": [],
            "console_errors": [],
            "exceptions": [],
        })
    return {
        "studio_html": str(html_path),
        "mode": "offline_fallback",
        "fallback_reason": reason,
        "captures": results,
    }


# ---------------------------------------------------------------------------
# Live Headless Chrome Three.js Probe
# ---------------------------------------------------------------------------

def _orbit_camera_js(yaw_deg: float, pitch_deg: float, zoom_scale: float) -> str:
    return f"""
(() => {{
  const st = window.__METROLOGY_THREE_STATE__;
  if (!st || !st.primaryCamera || !st.THREE) return false;
  const cam = st.primaryCamera;
  const T = st.THREE;
  const tgt = new T.Vector3(0, 0.8, 0);
  const off = cam.position.clone().sub(tgt);
  if ({yaw_deg} !== 0) off.applyAxisAngle(new T.Vector3(0, 1, 0), ({yaw_deg}) * Math.PI / 180);
  if ({pitch_deg} !== 0) {{
    const right = new T.Vector3(1, 0, 0).applyQuaternion(cam.quaternion).normalize();
    off.applyAxisAngle(right, ({pitch_deg}) * Math.PI / 180);
  }}
  if ({zoom_scale} !== 1.0 && {zoom_scale} > 0.1) off.multiplyScalar({zoom_scale});
  cam.position.copy(tgt).add(off);
  cam.lookAt(tgt);
  cam.updateMatrixWorld(true);
  return true;
}})();
"""


def _wait_animation_frames_js(frames: int) -> str:
    n = max(1, int(frames))
    return f"""
new Promise((resolve) => {{
  let left = {n};
  function step() {{
    if (--left <= 0) resolve(true);
    else requestAnimationFrame(step);
  }}
  requestAnimationFrame(step);
}});
"""


def probe_threejs_studio(
    html_path: str | Path,
    output_dir: str | Path,
    captures: Optional[Sequence[Dict[str, Any]]] = None,
    viewport: Tuple[int, int] = (1280, 720),
    wait_frames: int = 18,
    crop_to_canvas: bool = True,
    hide_selectors: Optional[Sequence[str]] = None,
    use_swiftshader: bool = False,
    allow_offline_fallback: bool = True,
    timeout_sec: float = 35.0,
) -> Dict[str, Any]:
    """
    Launch an ephemeral HTTP server + Headless Chrome CDP session to load a local
    Three.js HTML studio, extract live Three.js scene-graph & WebGL2 metrics, and
    capture clean PNG renders across requested scenes/presets/angles.

    Each item in `captures` supports:
      - `name`: string identifier for output PNG & JSON key
      - `query`: optional URL query string (e.g., "preset=ue5_wet_basalt&orbit=0")
      - `camera_yaw_deg`: optional extra horizontal camera rotation in degrees
      - `camera_pitch_deg`: optional extra vertical camera rotation in degrees
      - `camera_zoom_scale`: optional camera distance multiplier
    """
    studio_path = Path(html_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    shot_list = list(captures) if captures else [{"name": studio_path.stem, "query": "orbit=0"}]
    if not studio_path.is_file():
        return _offline_static_studio_probe(studio_path, shot_list, viewport, f"HTML not found: {studio_path}")

    chrome_bin = find_chrome_binary()
    if not chrome_bin:
        if allow_offline_fallback:
            return _offline_static_studio_probe(studio_path, shot_list, viewport, "Chrome/Chromium binary not found")
        raise FileNotFoundError("Google Chrome / Chromium binary not found.")

    # Try primary backend (Metal on macOS unless SwiftShader requested), then fallback to SwiftShader.
    backends = ["swiftshader"] if use_swiftshader else (["metal", "swiftshader"] if sys.platform == "darwin" else ["default", "swiftshader"])
    last_error = ""

    for backend in backends:
        srv: Optional[ThreadingHTTPServer] = None
        proc: Optional[subprocess.Popen[bytes]] = None
        cdp: Optional[StdlibCDPClient] = None
        profile_dir = tempfile.mkdtemp(prefix="teleion_metrology_chrome_")
        try:
            srv, http_port = make_probe_http_server(studio_path.parent, inject_three_proxy=True)
            cdp_port = pick_free_port()

            if backend == "metal":
                gl_args = ["--use-gl=angle", "--use-angle=metal"]
            elif backend == "swiftshader":
                gl_args = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
            else:
                gl_args = []

            cmd = [
                chrome_bin,
                "--headless=new",
                *gl_args,
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--no-first-run",
                "--no-default-browser-check",
                f"--window-size={viewport[0]},{viewport[1]}",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={profile_dir}",
                "about:blank",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

            ws_url = ""
            deadline = time.time() + min(18.0, timeout_sec)
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.5) as resp:
                        targets = json.loads(resp.read().decode("utf-8"))
                    pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                    if pages:
                        ws_url = pages[0]["webSocketDebuggerUrl"]
                        break
                except Exception:
                    time.sleep(0.2)
            if not ws_url:
                raise RuntimeError(f"Chrome CDP endpoint unavailable (backend={backend})")

            cdp = StdlibCDPClient(ws_url, timeout=timeout_sec)
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": NEW_DOCUMENT_GL_HOOK_JS})
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": int(viewport[0]), "height": int(viewport[1]), "deviceScaleFactor": 1, "mobile": False},
            )

            captured_records: List[Dict[str, Any]] = []
            for shot in shot_list:
                shot_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(shot.get("name", "shot")))
                query = str(shot.get("query", "")).lstrip("?")
                url = f"http://127.0.0.1:{http_port}/{studio_path.name}" + (f"?{query}" if query else "")

                err_start = len(cdp.console_errors)
                exc_start = len(cdp.exceptions)
                cdp.call("Page.navigate", {"url": url})

                # Wait for DOM + Three.js frames
                poll_until = time.time() + min(22.0, timeout_sec)
                while time.time() < poll_until:
                    ready = cdp.evaluate(
                        "document.readyState === 'complete' && ((window.__METROLOGY_THREE_STATE__ && window.__METROLOGY_THREE_STATE__.renderCalls >= 2) || (window.__METROLOGY_GL_STATS__ && window.__METROLOGY_GL_STATS__.drawCalls > 0))"
                    )
                    if ready:
                        break
                    time.sleep(0.25)

                # Optionally hide HUD overlays for clean canvas metrology capture
                if hide_selectors:
                    sel_json = json.dumps(list(hide_selectors))
                    cdp.evaluate(
                        f"({sel_json}).forEach(s => document.querySelectorAll(s).forEach(el => {{ el.style.display = 'none'; }})); true;"
                    )

                yaw = float(shot.get("camera_yaw_deg", 0.0))
                pitch = float(shot.get("camera_pitch_deg", 0.0))
                zoom = float(shot.get("camera_zoom_scale", 1.0))
                if yaw != 0.0 or pitch != 0.0 or zoom != 1.0:
                    cdp.evaluate(_orbit_camera_js(yaw, pitch, zoom))

                cdp.evaluate(_wait_animation_frames_js(wait_frames), await_promise=True)
                scene_data = cdp.evaluate(SCENE_EXTRACT_JS) or {}

                # Capture PNG (either cropped to the 3D WebGL canvas or full viewport)
                ss_params: Dict[str, Any] = {"format": "png"}
                if crop_to_canvas:
                    clip = cdp.evaluate(
                        "(() => { const c = document.querySelector('canvas'); if (!c) return null; const r = c.getBoundingClientRect(); return (r.width >= 64 && r.height >= 64) ? {x: r.left, y: r.top, width: r.width, height: r.height, scale: 1} : null; })()"
                    )
                    if isinstance(clip, dict):
                        ss_params["clip"] = clip

                shot_b64 = cdp.call("Page.captureScreenshot", ss_params).get("data", "")
                png_path = out_dir / f"live_threejs_{shot_name}.png"
                if shot_b64:
                    png_path.write_bytes(base64.b64decode(shot_b64))

                rec = {
                    "scene_name": shot_name,
                    "query": query,
                    "mode": f"live_chrome_{backend}",
                    "render_png_path": str(png_path) if shot_b64 else None,
                    "render_png_bytes": png_path.stat().st_size if png_path.is_file() else 0,
                    "camera_override": {"yaw_deg": yaw, "pitch_deg": pitch, "zoom_scale": zoom},
                    **scene_data,
                    "console_errors": cdp.console_errors[err_start:],
                    "exceptions": cdp.exceptions[exc_start:],
                }
                captured_records.append(rec)

            return {
                "studio_html": str(studio_path),
                "mode": f"live_chrome_{backend}",
                "chrome_binary": chrome_bin,
                "captures": captured_records,
            }

        except Exception as exc:
            last_error = f"{backend}: {exc}"
        finally:
            if cdp is not None:
                cdp.close()
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=4.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if srv is not None:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
            shutil.rmtree(profile_dir, ignore_errors=True)

    if allow_offline_fallback:
        return _offline_static_studio_probe(studio_path, shot_list, viewport, last_error or "Chrome launch failed")
    raise RuntimeError(f"Live Three.js probe failed across all backends: {last_error}")


# ---------------------------------------------------------------------------
# Lightweight GLB / GLTF Geometry Header Summary Helper
# ---------------------------------------------------------------------------

def probe_glb_gltf_summary(model_path: str | Path) -> Dict[str, Any]:
    """Quick pure-stdlib summary of a local .glb or .gltf file's meshes, accessors, and bounds."""
    path = Path(model_path).resolve()
    if not path.is_file():
        return {"path": str(path), "exists": False}

    gltf: Dict[str, Any] = {}
    if path.suffix.lower() == ".glb":
        raw = path.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            return {"path": str(path), "exists": True, "error": "Invalid GLB magic header"}
        chunk_len, chunk_type = struct.unpack("<II", raw[12:20])
        if chunk_type != 0x4E4F534A:  # JSON
            return {"path": str(path), "exists": True, "error": "First GLB chunk is not JSON"}
        gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    else:
        gltf = json.loads(path.read_text(encoding="utf-8"))

    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    submeshes = []
    total_verts = 0
    total_tris = 0
    gmin = [math.inf, math.inf, math.inf]
    gmax = [-math.inf, -math.inf, -math.inf]

    for mi, mesh in enumerate(meshes):
        m_name = mesh.get("name") or f"mesh_{mi}"
        for pi, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            v_count = 0
            bbox = None
            if pos_idx is not None and 0 <= pos_idx < len(accessors):
                acc = accessors[pos_idx]
                v_count = int(acc.get("count", 0))
                mn, mx = acc.get("min"), acc.get("max")
                if isinstance(mn, list) and isinstance(mx, list) and len(mn) >= 3 and len(mx) >= 3:
                    for k in range(3):
                        gmin[k] = min(gmin[k], float(mn[k]))
                        gmax[k] = max(gmax[k], float(mx[k]))
                    sz = [mx[k] - mn[k] for k in range(3)]
                    bbox = {"min": mn[:3], "max": mx[:3], "size": [round(x, 5) for x in sz]}
            idx_acc_i = prim.get("indices")
            if idx_acc_i is not None and 0 <= idx_acc_i < len(accessors):
                t_count = int(accessors[idx_acc_i].get("count", 0)) // 3
            else:
                t_count = v_count // 3
            total_verts += v_count
            total_tris += t_count
            submeshes.append({
                "name": f"{m_name}_prim{pi}" if len(mesh.get("primitives", [])) > 1 else m_name,
                "vertex_count": v_count,
                "triangle_count": t_count,
                "bbox": bbox,
                "material_index": prim.get("material"),
            })

    bounds = None
    if math.isfinite(gmin[0]) and math.isfinite(gmax[0]):
        sz = [gmax[k] - gmin[k] for k in range(3)]
        bounds = {
            "min": [round(v, 5) for v in gmin],
            "max": [round(v, 5) for v in gmax],
            "width": round(sz[0], 5),
            "height": round(sz[1], 5),
            "depth": round(sz[2], 5),
            "width_height_ratio": round(sz[0] / sz[1], 4) if sz[1] > 1e-9 else 0.0,
        }

    return {
        "path": str(path),
        "exists": True,
        "format": path.suffix.lower().lstrip("."),
        "bytes": path.stat().st_size,
        "mesh_count": len(meshes),
        "submesh_count": len(submeshes),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "bounds": bounds,
        "submeshes_summary": submeshes,
    }


# ---------------------------------------------------------------------------
# Multi-Source Real-Reference Collector
# ---------------------------------------------------------------------------

def collect_reference_sources(
    extra_photos: Optional[Sequence[str | Path]] = None,
    extra_videos: Optional[Sequence[str | Path]] = None,
    extra_models: Optional[Sequence[str | Path]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Collect and validate real-world and studio reference assets dynamically via
    `Path.home()` and project-relative paths (ZERO hardcoded user paths):
      - Caller-supplied local photos / videos / 3D models
      - Cached NASA / Wikimedia real photo setpoints in ~/.cache/teleion-photo-setpoints/
      - Curated Capstone master plates & remixes in capstone_showcase/
      - Rendered MP4 showcase videos in ~/Movies/Antigravity-Capstone-2026/ & capstone_showcase/videos/
      - Sibling open 3D models (.glb / .gltf / .obj) in ../teleion-3d-foundry/open_3d_models/
      - Local Three.js HTML studios
    """
    root = (repo_root or REPO_ROOT).resolve()
    home = Path.home()
    projects_dir = root.parent

    result: Dict[str, Any] = {
        "repo_root": str(root),
        "explicit_photos": [],
        "explicit_videos": [],
        "explicit_models": [],
        "cached_nasa_wikimedia_photos": [],
        "capstone_master_plates": [],
        "capstone_remixes": [],
        "rendered_videos": [],
        "local_3d_models": [],
        "threejs_studios": [],
    }

    for p in extra_photos or []:
        fp = Path(p).expanduser().resolve()
        if fp.is_file():
            result["explicit_photos"].append({"name": fp.name, "path": str(fp), "bytes": fp.stat().st_size})

    for v in extra_videos or []:
        fv = Path(v).expanduser().resolve()
        if fv.is_file():
            result["explicit_videos"].append({"name": fv.name, "path": str(fv), "bytes": fv.stat().st_size})

    for m in extra_models or []:
        fm = Path(m).expanduser().resolve()
        if fm.is_file():
            result["explicit_models"].append({"name": fm.name, "path": str(fm), "bytes": fm.stat().st_size})

    # 1. Cached NASA / Wikimedia real photo setpoints
    cache_dir = home / ".cache" / "teleion-photo-setpoints"
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            groups = manifest.get("aircraft", {}) if isinstance(manifest, dict) else {}
            for cat, entries in groups.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    fname = entry.get("cache_filename", "")
                    cand_a = cache_dir / cat / fname
                    cand_b = cache_dir / fname
                    actual = cand_a if cand_a.is_file() else (cand_b if cand_b.is_file() else None)
                    if actual is not None:
                        result["cached_nasa_wikimedia_photos"].append({
                            "category": cat,
                            "source": entry.get("source", "cache"),
                            "source_id": entry.get("source_id", ""),
                            "title": entry.get("title", fname),
                            "license": entry.get("license", ""),
                            "credit": entry.get("credit", ""),
                            "authenticity_score": entry.get("authenticity_score", 100.0),
                            "native_resolution": entry.get("native_resolution"),
                            "path": str(actual),
                        })
        except Exception:
            pass
    elif cache_dir.is_dir():
        for img in sorted(cache_dir.rglob("*")):
            if img.is_file() and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                result["cached_nasa_wikimedia_photos"].append({
                    "category": img.parent.name,
                    "source": "cache_scan",
                    "title": img.stem,
                    "path": str(img),
                })

    # 2. Capstone showcase master plates & remixes
    photos_dir = root / "capstone_showcase" / "photos"
    if photos_dir.is_dir():
        for img in sorted(photos_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                result["capstone_master_plates"].append({
                    "name": img.name,
                    "path": str(img),
                    "bytes": img.stat().st_size,
                })

    remixes_dir = root / "capstone_showcase" / "remixes"
    if remixes_dir.is_dir():
        for img in sorted(remixes_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                result["capstone_remixes"].append({
                    "name": img.name,
                    "path": str(img),
                    "bytes": img.stat().st_size,
                })

    # 3. Rendered MP4 videos
    video_dirs = [
        home / "Movies" / "Antigravity-Capstone-2026",
        root / "capstone_showcase" / "videos",
    ]
    seen_vids = set()
    for vdir in video_dirs:
        if vdir.is_dir():
            for vid in sorted(vdir.iterdir()):
                if vid.is_file() and vid.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
                    rv = str(vid.resolve())
                    if rv not in seen_vids:
                        seen_vids.add(rv)
                        result["rendered_videos"].append({
                            "name": vid.name,
                            "path": rv,
                            "bytes": vid.stat().st_size,
                        })

    # 4. Local 3D models (.glb / .gltf / .obj)
    model_roots = [
        projects_dir / "teleion-3d-foundry" / "open_3d_models",
        projects_dir / "teleion-3d-foundry" / "qoctree_refiner" / "exports",
        projects_dir / "teleion-3d-foundry" / "threejs-hyperreal-world" / "models",
    ]
    for mroot in model_roots:
        if mroot.is_dir():
            for mod in sorted(mroot.rglob("*")):
                if mod.is_file() and mod.suffix.lower() in (".glb", ".gltf", ".obj"):
                    result["local_3d_models"].append({
                        "name": mod.name,
                        "format": mod.suffix.lower().lstrip("."),
                        "path": str(mod.resolve()),
                        "bytes": mod.stat().st_size,
                    })

    # 5. Three.js HTML studios
    studio_candidates = [
        root / "ThreeHyperrealStudio.html",
        projects_dir / "omnilayer-studio" / "AdaptiveMesh3D.html",
        projects_dir / "teleion-3d-foundry" / "threejs-hyperreal-world" / "Open.html",
    ]
    for st in studio_candidates:
        if st.is_file():
            result["threejs_studios"].append({
                "name": st.name,
                "project": st.parent.name,
                "path": str(st.resolve()),
                "bytes": st.stat().st_size,
            })

    result["counts"] = {
        "cached_nasa_wikimedia_photos": len(result["cached_nasa_wikimedia_photos"]),
        "capstone_master_plates": len(result["capstone_master_plates"]),
        "capstone_remixes": len(result["capstone_remixes"]),
        "rendered_videos": len(result["rendered_videos"]),
        "local_3d_models": len(result["local_3d_models"]),
        "threejs_studios": len(result["threejs_studios"]),
    }
    return result


# ---------------------------------------------------------------------------
# CLI Self-Test
# ---------------------------------------------------------------------------

def main() -> int:
    sources = collect_reference_sources()
    print("[Multi-Source Reference Collector]", json.dumps(sources["counts"], indent=2))

    studio = REPO_ROOT / "ThreeHyperrealStudio.html"
    probe_out = HARNESS_DIR / "live_probe_captures"
    report = probe_threejs_studio(
        html_path=studio,
        output_dir=probe_out,
        captures=[
            {"name": "ue5_wet_basalt", "query": "preset=ue5_wet_basalt&orbit=0"},
            {"name": "bronze_sunset_gt", "query": "preset=bronze_sunset_gt&orbit=0"},
        ],
        viewport=(1280, 720),
        wait_frames=12,
        hide_selectors=[".hud-top", ".hud-bottom", ".nav-strip"],
    )
    out_json = probe_out / "live_threejs_probe_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Live Three.js Probe] mode={report['mode']} -> {out_json}")
    for cap in report.get("captures", []):
        print(
            f"  - {cap['scene_name']}: hooked={cap.get('three_hooked')} "
            f"meshes={cap.get('total_mesh_count')} tris={cap.get('total_triangles')} "
            f"gl_tris={cap.get('webgl_info', {}).get('rendered_triangles')} "
            f"overlaps={len(cap.get('pairwise_aabb_overlaps', []))} "
            f"png={cap.get('render_png_bytes', 0)}B "
            f"errs={len(cap.get('console_errors', [])) + len(cap.get('exceptions', []))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
