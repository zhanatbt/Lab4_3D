"""
Задание №4 — Виртуальный Город (OpenGL)
========================================
Управление:
  1 … 9     — переключение между камерами (разные углы и расстояния)
  Пробел    — циклический перебор камер
  ESC       — выход

Камеры:
  1 — общий вид (юго-восток)
  2 — вид сверху (зенит)
  3 — улица (вдоль радиальной дороги)
  4 — вид с севера
  5 — вид с запада, низко
  6 — вид с реки
  7 — вид на деловой центр вблизи
  8 — вид с пригорода
  9 — панорама с высоты птичьего полёта
"""

import sys, math, random
import pygame
from pygame.locals import *
from OpenGL.GL  import *
from OpenGL.GLU import *
import numpy as np

W, H = 1280, 800
random.seed(42)
np.random.seed(7)

def _noise(sz, oct=4, seed=None):
    rng = np.random.default_rng(seed)
    a = np.zeros((sz, sz), np.float32)
    fr = amp = 1.0
    for _ in range(oct):
        s = max(1, int(sz / fr))
        raw = rng.random((s + 2, s + 2)).astype(np.float32)
        xs = np.linspace(0, s, sz)
        ys = np.linspace(0, s, sz)
        xi = np.clip(xs.astype(int), 0, s - 1)
        yi = np.clip(ys.astype(int), 0, s - 1)
        xf = xs - xi; yf = ys - yi
        a += (raw[yi, xi]   * (1-xf)*(1-yf) +
              raw[yi, xi+1] *    xf *(1-yf) +
              raw[yi+1, xi] * (1-xf)*   yf  +
              raw[yi+1, xi+1]*   xf *   yf  ) * amp
        fr *= 2; amp *= 0.5
    a -= a.min(); mx = a.max()
    return a / mx if mx else a


def make_tex(arr):
    arr = np.asarray(arr, dtype=np.uint8)
    th, tw = arr.shape[:2]
    t = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, t)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGB, tw, th,
                      GL_RGB, GL_UNSIGNED_BYTE, arr.tobytes())
    return t


def mk_grass(sz=512):
    n = _noise(sz, 6, seed=1)
    r = np.clip(30 + n*50,  0, 255)
    g = np.clip(90 + n*85,  0, 255)
    b = np.clip(15 + n*25,  0, 255)
    return np.stack([r, g, b], 2).astype(np.uint8)


def mk_road(sz=512):
    n = _noise(sz, 3, seed=2)
    v = np.clip(48 + n*28, 0, 255).astype(np.int16)
    arr = np.stack([v, v, v], 2)
    mid = sz // 2
    dash_len = sz // 10
    for y in range(sz):
        if (y // dash_len) % 2 == 0:
            arr[y, mid-3:mid+3] = [215, 185, 0]
    arr[:, 6:12]        = [200, 200, 200]
    arr[:, sz-12:sz-6]  = [200, 200, 200]
    return np.clip(arr, 0, 255).astype(np.uint8)


def mk_sidewalk(sz=256):
    arr = np.full((sz, sz, 3), 182, dtype=np.int16)
    tile = sz // 8
    for r in range(sz // tile + 1):
        y = r * tile
        arr[max(0,y-1):y+2, :] = [95, 95, 95]
    for c in range(sz // tile + 1):
        x = c * tile
        arr[:, max(0,x-1):x+2] = [95, 95, 95]
    n = (_noise(sz, 2, seed=3) * 12 - 6).astype(np.int16)
    return np.clip(arr + n[:, :, np.newaxis], 130, 215).astype(np.uint8)


def mk_zebra(sz=256):
    """
    Зебра: полосы идут ВДОЛЬ оси X текстуры (горизонтальные полосы в пространстве текстуры).
    При наложении на quad, вытянутый поперёк дороги, полосы будут
    перпендикулярны направлению движения — как и должно быть.
    """
    arr = np.zeros((sz, sz, 3), np.uint8)
    stripe = sz // 10   # 10 полос
    for i in range(0, sz, stripe * 2):
        arr[:, i:i+stripe] = [230, 230, 230]   # белые полосы — по оси X
    return arr


def mk_curb(sz=128):
    n = _noise(sz, 2, seed=4)
    v = np.clip(170 + n*32, 0, 255).astype(np.uint8)
    return np.stack([v, v, v], 2)


def mk_concrete(sz=128):
    n = _noise(sz, 3, seed=5)
    v = np.clip(148 + n*38, 0, 255).astype(np.uint8)
    return np.stack([v, v, v], 2)


def mk_brick(sz=256):
    arr = np.zeros((sz, sz, 3), np.uint8)
    bh, bw = 20, 44
    rng = np.random.default_rng(6)
    for row in range(sz // bh + 1):
        off = (bw // 2) if row % 2 else 0
        y0 = row * bh; y1 = min(y0 + bh - 3, sz)
        for col in range(-1, sz // bw + 2):
            x0 = col * bw + off; x1 = min(x0 + bw - 3, sz); x0 = max(x0, 0)
            if x0 >= sz or x1 <= 0: continue
            rc = [int(rng.integers(150, 205)),
                  int(rng.integers(68,  105)),
                  int(rng.integers(45,   80))]
            arr[y0:y1, x0:x1] = rc
    arr[arr.sum(2) == 0] = [175, 168, 162]
    noise = (_noise(sz, 2, seed=7) * 18 - 9).astype(np.int16)
    return np.clip(arr.astype(np.int16) + noise[:, :, None], 0, 255).astype(np.uint8)


def mk_glass_facade(cols=5, rows=12, sz=512, seed=0):
    """
    Стеклянный фасад в стиле нью-йоркских небоскрёбов:
    тёмно-синее/серое стекло + алюминиевая рама между панелями.
    Часть окон чуть светлее (отражение неба).
    """
    rng = np.random.default_rng(seed + 10)

    base_r, base_g, base_b = 42, 55, 75

    arr = np.full((sz, sz, 3), [base_r, base_g, base_b], dtype=np.int16)

    fh = sz // rows
    cw = sz // cols
    frame_w = max(3, cw // 10)

    frame_color = [140, 148, 155]

    for r in range(rows):
        y0 = r * fh
        arr[y0:y0+frame_w, :] = frame_color

        for c in range(cols):
            x0 = c * cw
            arr[:, x0:x0+frame_w] = frame_color

            px0 = x0 + frame_w
            px1 = x0 + cw
            py0 = y0 + frame_w
            py1 = y0 + fh

            if px1 <= px0 or py1 <= py0:
                continue

            reflect = rng.random()
            if reflect > 0.75:
                dr, dg, db = int(rng.integers(20, 45)), int(rng.integers(30, 60)), int(rng.integers(40, 80))
            elif reflect > 0.45:
                dr, dg, db = int(rng.integers(5, 18)), int(rng.integers(8, 22)), int(rng.integers(10, 30))
            else:
                dr, dg, db = int(rng.integers(-10, 5)), int(rng.integers(-8, 8)), int(rng.integers(-5, 10))

            arr[py0:py1, px0:px1, 0] = np.clip(base_r + dr, 15, 180)
            arr[py0:py1, px0:px1, 1] = np.clip(base_g + dg, 20, 190)
            arr[py0:py1, px0:px1, 2] = np.clip(base_b + db, 30, 220)

            bw = max(2, (px1-px0)//5)
            bh2 = max(2, (py1-py0)//4)
            arr[py0:py0+bh2, px0:px0+bw] = np.clip(
                arr[py0:py0+bh2, px0:px0+bw] + [30, 35, 40], 0, 255)

    noise = rng.integers(-4, 4, (sz, sz, 3), dtype=np.int16)
    return np.clip(arr + noise, 0, 255).astype(np.uint8)


def mk_roof(sz=256):
    n = _noise(sz, 3, seed=8)
    return np.stack([np.clip(92+n*48,0,255),
                     np.clip(30+n*20,0,255),
                     np.clip(22+n*14,0,255)], 2).astype(np.uint8)


def mk_cottage_facade(sz=256, seed=0):
    """
    Фасад пригородного дома: штукатурка + окна + дверь.
    Текстура ориентирована: низ = низ дома, верх = верх.
    (0,0) = левый нижний угол, (1,1) = правый верхний.
    """
    rng = np.random.default_rng(seed + 100)
    wall_color = [
        int(rng.integers(195, 235)),
        int(rng.integers(185, 220)),
        int(rng.integers(160, 200)),
    ]
    arr = np.full((sz, sz, 3), wall_color, dtype=np.int16)

    n = _noise(sz, 4, seed=seed+10)
    arr += (n * 14 - 7).astype(np.int16)[:, :, None]

    frame_color = [max(0, wall_color[0]-55),
                   max(0, wall_color[1]-55),
                   max(0, wall_color[2]-55)]

    win_y_start = sz // 2
    win_y_end   = sz * 3 // 4
    win_h = win_y_end - win_y_start
    win_w = sz // 5
    win_positions_x = [sz // 5 - win_w // 2, 3 * sz // 5 - win_w // 2]

    for wx in win_positions_x:
        wy = win_y_start
        arr[wy-4:wy+win_h+4, wx-4:wx+win_w+4] = frame_color
        arr[wy:wy+win_h, wx:wx+win_w] = [180, 210, 235]
        arr[wy:wy+win_h, wx+win_w//2-1:wx+win_w//2+1] = frame_color
        arr[wy+win_h//2-1:wy+win_h//2+1, wx:wx+win_w] = frame_color

    door_w = sz // 5; door_h = sz // 3
    dx = sz // 2 - door_w // 2
    dy = 4
    arr[dy-4:dy+door_h+4, dx-4:dx+door_w+4] = frame_color
    door_color = rng.integers(55, 110, 3).tolist()
    arr[dy:dy+door_h, dx:dx+door_w] = door_color
    knob_x = dx + door_w - door_w // 5; knob_y = dy + door_h // 2
    arr[knob_y-3:knob_y+3, knob_x-3:knob_x+3] = [200, 160, 40]
    arr[0:6, dx-8:dx+door_w+8] = [130, 125, 120]

    return np.clip(arr, 0, 255).astype(np.uint8)


def mk_water(sz=128):
    n = _noise(sz, 5, seed=9)
    r = np.clip( 8 + n*18, 0, 255)
    g = np.clip(60 + n*55, 0, 255)
    b = np.clip(140+ n*80, 0, 255)
    return np.stack([r, g, b], 2).astype(np.uint8)



def smat(amb, dif, spec, sh):
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT,  amb)
    glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE,  dif)
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, spec)
    glMaterialf (GL_FRONT_AND_BACK, GL_SHININESS, sh)


def box(x, y, z, sx, sy, sz_,
        t_side, t_top=None,
        rx=1.0, ry=1.0,
        t_front=None, t_back=None):
    """
    Параллелепипед с нормалями и UV.
    t_front / t_back — отдельная текстура для фасада (±Z).
    UV: (0,0) = левый нижний, (rx,ry) = правый верхний грани.
    """
    if t_top   is None: t_top   = t_side
    if t_front is None: t_front = t_side
    if t_back  is None: t_back  = t_side

    hx, hy, hz = sx/2, sy/2, sz_/2
    cx, cy, cz = x, y + hy, z

    def quad(nm, vts, tex, u0=0.0, u1=1.0, v0=0.0, v1=1.0):
        glBindTexture(GL_TEXTURE_2D, tex)
        glBegin(GL_QUADS)
        glNormal3fv(nm)
        # CCW: bl, br, tr, tl → v=0 внизу, v=1 вверху
        uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        for (vx, vy, vz), (u, v) in zip(vts, uvs):
            glTexCoord2f(u, v); glVertex3f(vx, vy, vz)
        glEnd()

    quad((0,0,1),
         [(cx-hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz+hz),
          (cx+hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz+hz)],
         t_front, 0, rx, 0, ry)
    # Back (-Z)
    quad((0,0,-1),
         [(cx+hx, cy-hy, cz-hz), (cx-hx, cy-hy, cz-hz),
          (cx-hx, cy+hy, cz-hz), (cx+hx, cy+hy, cz-hz)],
         t_back, 0, rx, 0, ry)
    # Left (-X)
    quad((-1,0,0),
         [(cx-hx, cy-hy, cz-hz), (cx-hx, cy-hy, cz+hz),
          (cx-hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz-hz)],
         t_side, 0, rx, 0, ry)
    # Right (+X)
    quad((1,0,0),
         [(cx+hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz-hz),
          (cx+hx, cy+hy, cz-hz), (cx+hx, cy+hy, cz+hz)],
         t_side, 0, rx, 0, ry)
    # Top
    quad((0,1,0),
         [(cx-hx, cy+hy, cz-hz), (cx+hx, cy+hy, cz-hz),
          (cx+hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz+hz)],
         t_top)
    # Bottom
    quad((0,-1,0),
         [(cx-hx, cy-hy, cz-hz), (cx-hx, cy-hy, cz+hz),
          (cx+hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz-hz)],
         t_top)



def _shadow_matrix(lx, ly, lz):
    """
    Матрица проекции тени на плоскость Y=0 (column-major для glMultMatrixf).
    Формула: для плоскости ny=1, d=0: M = (dot)*I - outer(n, L)
    dot = lx*0 + ly*1 + lz*0 + 1*0 = ly
    """
    d = ly
    return (GLfloat * 16)(
        d,    0,  0,  0,
       -lx,   0, -lz, -1,
        0,    0,  d,  0,
        0,    0,  0,  d,
    )


class ShadowRenderer:
    def __init__(self, city):
        self.city = city

    def _write_ground_stencil(self):
        """Записываем в stencil буфер маску земли (Y=0 плоскость)."""
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
        glDepthMask(GL_FALSE)
        glStencilFunc(GL_ALWAYS, 1, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE)
        glDisable(GL_TEXTURE_2D)
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glVertex3f(-250, 0.01, -250)
        glVertex3f( 250, 0.01, -250)
        glVertex3f( 250, 0.01,  250)
        glVertex3f(-250, 0.01,  250)
        glEnd()
        glEnable(GL_TEXTURE_2D)
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)
        glDepthMask(GL_TRUE)

    def _begin_shadow(self, lx, ly, lz):
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(0, 0, 0, 0.38)
        glDepthMask(GL_FALSE)
        glStencilFunc(GL_EQUAL, 1, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_INCR)
        glPushMatrix()
        glMultMatrixf(_shadow_matrix(lx, ly, lz))
        glTranslatef(0, 0.08, 0)

    def _end_shadow(self):
        glPopMatrix()
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glStencilFunc(GL_ALWAYS, 0, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP)

    def draw(self):
        c = self.city
        lx, ly, lz = c.sun_pos
        if ly < 2.0:
            return

        self._write_ground_stencil()

        self._begin_shadow(lx, ly, lz)
        q = gluNewQuadric()
        for b in c.center:
            px, pz, h = b['pos'][0], b['pos'][1], b['h']
            if b['type'] == 'cyl':
                glPushMatrix()
                glTranslatef(px, 0, pz); glRotatef(-90, 1, 0, 0)
                gluCylinder(q, b['r'], b['r']*0.88, h, 24, 1)
                glPopMatrix()
            else:
                w = b.get('w', 6); wz = b.get('wz', w)
                _shadow_box(px, 0, pz, w, h, wz)
                if b['type'] == 'spire':
                    # Шпиль
                    glPushMatrix()
                    glTranslatef(px, h, pz); glRotatef(-90, 1, 0, 0)
                    gluCylinder(gluNewQuadric(), 0.50, 0, 14, 18, 4)
                    glPopMatrix()
        self._end_shadow()

        self._begin_shadow(lx, ly, lz)
        for b in c.suburb:
            px, pz = b['pos']
            gy = b.get('gy', 0)
            rot = b.get('rot', 0)
            glPushMatrix()
            glTranslatef(px, gy, pz)
            glRotatef(rot, 0, 1, 0)
            _shadow_box(0, 0, 0, b['w'], b['h'], b['wz'])
            glPopMatrix()
        self._end_shadow()

        self._begin_shadow(lx, ly, lz)
        for tx, tz, sc in c.trees:
            glPushMatrix()
            glTranslatef(tx, 0, tz); glScalef(sc, sc, sc)
            glTranslatef(0, 0, 0); glRotatef(-90, 1, 0, 0)
            gluCylinder(gluNewQuadric(), 0.42, 0.30, 5*sc, 8, 1)
            for yb, rb in [(4.0, 3.5), (5.6, 2.8), (7.0, 2.1)]:
                glPushMatrix(); glTranslatef(0, yb*sc, 0)
                gluCylinder(gluNewQuadric(), rb*sc, 0.05, 2.9*sc, 12, 1)
                glPopMatrix()
            glPopMatrix()
        self._end_shadow()


def _shadow_box(x, y, z, sx, sy, sz_):
    """Рисует грани параллелепипеда без текстур (для теней)."""
    hx, hy, hz = sx/2, sy/2, sz_/2
    cx, cy, cz = x, y + hy, z
    faces = [
        [(cx-hx,cy-hy,cz+hz),(cx+hx,cy-hy,cz+hz),(cx+hx,cy+hy,cz+hz),(cx-hx,cy+hy,cz+hz)],
        [(cx+hx,cy-hy,cz-hz),(cx-hx,cy-hy,cz-hz),(cx-hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz-hz)],
        [(cx-hx,cy-hy,cz-hz),(cx-hx,cy-hy,cz+hz),(cx-hx,cy+hy,cz+hz),(cx-hx,cy+hy,cz-hz)],
        [(cx+hx,cy-hy,cz+hz),(cx+hx,cy-hy,cz-hz),(cx+hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz+hz)],
        [(cx-hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz+hz),(cx-hx,cy+hy,cz+hz)],
    ]
    glBegin(GL_QUADS)
    for face in faces:
        for v in face:
            glVertex3fv(v)
    glEnd()



class Camera:
    # 9 фиксированных камер под разными углами и расстояниями
    # Формат: (eye_x, eye_y, eye_z,  target_x, target_y, target_z)
    PRESETS = [
        ( 90,  55,  90,   0,  8,  0),   # 1: общий вид (юго-восток)
        (  0, 200,   0,   0,  0,  1),   # 2: вид строго сверху (зенит)
        (  0,   4,  80,   0,  4,  0),   # 3: улица (на север, низко)
        (  0,  40,-100,   0, 12,  0),   # 4: вид с севера
        (-90,   6,   0,   0,  6,  0),   # 5: вид с запада, низко
        (-60,  14,  35,   0,  5,  0),   # 6: вид с запада-юга (река)
        (-28,  20,  28,   0, 18,  0),   # 7: вблизи центра
        ( 95,  10,  30,   0,  8,  0),   # 8: из пригорода (восток)
        ( 30, 130, 180,   0,  0,  0),   # 9: панорама с высоты
    ]

    def __init__(self):
        self._preset_idx = 0
        self._apply_preset(0)

    def _apply_preset(self, idx):
        self._preset_idx = idx % len(self.PRESETS)
        p = self.PRESETS[self._preset_idx]
        self._eye    = list(p[0:3])
        self._target = list(p[3:6])

    def handle_event(self, ev):
        if ev.type == KEYDOWN:
            keys_map = {
                K_1: 0, K_2: 1, K_3: 2, K_4: 3, K_5: 4,
                K_6: 5, K_7: 6, K_8: 7, K_9: 8,
            }
            if ev.key in keys_map:
                self._apply_preset(keys_map[ev.key])

    def update(self, dt, keys, cycle):
        if cycle:
            self._apply_preset(self._preset_idx + 1)

    def apply(self):
        ex, ey, ez = self._eye
        tx, ty, tz = self._target
        gluLookAt(ex, ey, ez, tx, ty, tz, 0, 1, 0)



def _point_in_ring(px, pz, r_min, r_max):
    """Проверка: точка (px,pz) попадает в кольцо радиусов r_min..r_max."""
    d2 = px*px + pz*pz
    return r_min*r_min <= d2 <= r_max*r_max


def _point_near_radial(px, pz, road_hw=5.5, road_reach=220):
    """Проверка: точка рядом с одной из 4 радиальных дорог (0°,90°,180°,270°)."""
    for ang in [0, 90, 180, 270]:
        rad = math.radians(ang)
        cx, cz = math.cos(rad), math.sin(rad)
        px2, pz2 = -math.sin(rad), math.cos(rad)
        # Проекция точки на ось дороги
        proj  = px*cx + pz*cz
        perp  = abs(px*px2 + pz*pz2)
        if 44 <= proj <= road_reach and perp <= road_hw:
            return True
    return False


def _suburb_position_ok(px, pz, existing, min_dist=12.0):
    """Проверяем что пригородный дом не на дороге и не слишком близко к другим."""
    if _point_in_ring(px, pz, 28, 50):
        return False
    if _point_near_radial(px, pz, road_hw=7.0):
        return False
    if px*px + pz*pz < 30*30:
        return False
    for (ex, ez) in existing:
        if (px-ex)**2 + (pz-ez)**2 < min_dist**2:
            return False
    return True


class VirtualCity:

    def __init__(self):
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
        pygame.display.gl_set_attribute(pygame.GL_STENCIL_SIZE, 8)
        pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Задание №4 — Виртуальный Город")
        self.clock     = pygame.time.Clock()
        self.sun_angle = 0.9
        self.car_angle = 0.0
        self.sun_pos   = (200.0, 120.0, 60.0)
        self.cam       = Camera()
        self.shadow    = ShadowRenderer(self)
        self._init_gl()
        self._build_tex()
        self._gen_city()


    def _init_gl(self):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_NORMALIZE)
        glEnable(GL_MULTISAMPLE)
        glEnable(GL_LINE_SMOOTH);    glHint(GL_LINE_SMOOTH_HINT,    GL_NICEST)
        glEnable(GL_POLYGON_SMOOTH); glHint(GL_POLYGON_SMOOTH_HINT, GL_NICEST)
        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE,  GL_LINEAR)
        glFogf(GL_FOG_START, 190.0)
        glFogf(GL_FOG_END,   380.0)
        glEnable(GL_TEXTURE_2D)
        glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)
        glEnable(GL_STENCIL_TEST)
        glMatrixMode(GL_PROJECTION)
        gluPerspective(55, W / H, 0.2, 600.0)
        glMatrixMode(GL_MODELVIEW)


    def _build_tex(self):
        self.T_grass    = make_tex(mk_grass())
        self.T_road     = make_tex(mk_road())
        self.T_curb     = make_tex(mk_curb())
        self.T_sidewalk = make_tex(mk_sidewalk())
        self.T_zebra    = make_tex(mk_zebra())
        self.T_brick    = make_tex(mk_brick())
        self.T_roof     = make_tex(mk_roof())
        self.T_concrete = make_tex(mk_concrete())
        self.T_water    = make_tex(mk_water())
        self.T_facade   = [make_tex(mk_glass_facade(c, r, seed=i))
                           for i, (c, r) in enumerate([(4,10),(5,14),(6,12),(3,9)])]
        self.T_cottage  = [make_tex(mk_cottage_facade(seed=i)) for i in range(14)]


    def _gen_city(self):
        self.center = [
            {'type':'cyl',   'pos':(  0,   0), 'h':42, 'r':6,           'fi':2},
            {'type':'spire', 'pos':(-13,  -9), 'h':36, 'w':8, 'wz':8,  'fi':1},
            {'type':'box',   'pos':( 12,   8), 'h':30, 'w':7, 'wz':7,  'fi':0},
            {'type':'box',   'pos': (-7,  13), 'h':24, 'w':6, 'wz':9,  'fi':3},
            {'type':'box',   'pos':(  8, -14), 'h':38, 'w':5, 'wz':5,  'fi':2},
            {'type':'box',   'pos':(-17,   5), 'h':20, 'w':9, 'wz':6,  'fi':1},
        ]

        self.suburb = []
        rng_s = random.Random(42)
        existing_positions = []
        attempts = 0
        while len(self.suburb) < 14 and attempts < 2000:
            attempts += 1
            a = rng_s.uniform(0, 2*math.pi)
            d = rng_s.uniform(52, 115)
            px, pz = math.cos(a)*d, math.sin(a)*d
            if not _suburb_position_ok(px, pz, existing_positions):
                continue
            existing_positions.append((px, pz))
            self.suburb.append({
                'pos': (px, pz),
                'h':   rng_s.uniform(4, 9),
                'w':   rng_s.uniform(5, 8),
                'wz':  rng_s.uniform(5, 8),
                'rot': rng_s.uniform(0, 360),
                'gy':  rng_s.uniform(0.0, 1.4),
            })

        self.trees = []
        for _ in range(32):
            a = random.uniform(0, 2*math.pi)
            d = random.uniform(28, 115)
            if 20 < d < 46: continue
            tx, tz = math.cos(a)*d, math.sin(a)*d
            # Деревья тоже не на дороге
            if _point_in_ring(tx, tz, 30, 48): continue
            if _point_near_radial(tx, tz, road_hw=6.0): continue
            self.trees.append((tx, tz, random.uniform(0.65, 1.3)))


    def _lighting(self, dt):
        self.sun_angle += dt * 0.06
        sa = self.sun_angle
        lx = 200*math.cos(sa)
        ly = 130*math.sin(sa)
        lz =  70*math.sin(sa*0.65)
        self.sun_pos = (lx, max(ly, 0.5), lz)

        day  = max(0.0, math.sin(sa))
        gold = max(0.0, 1.0 - abs(math.sin(sa) - 0.25)*8)

        sr = min(1.0, 0.92 + 0.08*gold)
        sg = min(1.0, 0.80 + 0.20*day - 0.30*gold)
        sb = min(1.0, 0.65*day)
        si = 0.05 + day*1.05

        glLightfv(GL_LIGHT0, GL_POSITION, [lx, ly, lz, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  [sr*si, sg*si, sb*si, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [sr*0.5*day, sg*0.5*day, sb*0.5*day, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.04, 0.04, 0.06, 1.0])

        sky = 0.06 + 0.25*day
        glLightfv(GL_LIGHT1, GL_POSITION, [0, 1, 0, 0.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE,  [sky*0.6, sky*0.85, sky*1.1, 1.0])
        glLightfv(GL_LIGHT1, GL_AMBIENT,  [sky*0.4, sky*0.5,  sky*0.7, 1.0])

        sky_r = 0.04 + 0.52*day + 0.28*gold
        sky_g = 0.04 + 0.62*day - 0.08*gold
        sky_b = 0.12 + 0.72*day - 0.28*gold
        glClearColor(sky_r, sky_g, sky_b, 1.0)
        glFogfv(GL_FOG_COLOR, [sky_r*0.85, sky_g*0.85, sky_b*0.85, 1.0])


    def _ground_geom(self):
        S = 250.0; R = 28.0
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(-S, 0, -S)
        glTexCoord2f(R, 0); glVertex3f( S, 0, -S)
        glTexCoord2f(R, R); glVertex3f( S, 0,  S)
        glTexCoord2f(0, R); glVertex3f(-S, 0,  S)
        glEnd()

    def _ground(self):
        smat([1,1,1,1], [1,1,1,1], [0.04,0.04,0.04,1], 3)
        glBindTexture(GL_TEXTURE_2D, self.T_grass)
        self._ground_geom()


    def _roads(self):
        YBASE     = 0.18
        YTEX      = YBASE + 0.01
        YCURB     = 0.15
        YSIDEWALK = 0.10
        YZEBRA    = YTEX + 0.01
        HW        = 4.5

        glDisable(GL_TEXTURE_2D)
        smat([0.14,0.14,0.14,1],[0.18,0.18,0.18,1],[0.1,0.1,0.1,1], 16)

        glBegin(GL_QUAD_STRIP)
        for i in range(0, 363, 2):
            rad = math.radians(i); glNormal3f(0,1,0)
            glVertex3f(math.cos(rad)*33.0, YBASE, math.sin(rad)*33.0)
            glVertex3f(math.cos(rad)*44.0, YBASE, math.sin(rad)*44.0)
        glEnd()

        for ang in [0, 90, 180, 270]:
            rad = math.radians(ang)
            cx, cz = math.cos(rad), math.sin(rad)
            px, pz = -math.sin(rad), math.cos(rad)
            x0s,z0s = cx*44, cz*44; x1s,z1s = cx*220, cz*220
            glBegin(GL_QUADS); glNormal3f(0,1,0)
            glVertex3f(x0s+px*HW,YBASE,z0s+pz*HW)
            glVertex3f(x0s-px*HW,YBASE,z0s-pz*HW)
            glVertex3f(x1s-px*HW,YBASE,z1s-pz*HW)
            glVertex3f(x1s+px*HW,YBASE,z1s+pz*HW)
            glEnd()

        glEnable(GL_TEXTURE_2D)
        smat([1,1,1,1],[0.80,0.80,0.80,1],[0.18,0.18,0.18,1], 20)
        glBindTexture(GL_TEXTURE_2D, self.T_road)

        glBegin(GL_QUAD_STRIP)
        for i in range(0, 363, 2):
            rad = math.radians(i); t = i/18.0; glNormal3f(0,1,0)
            glTexCoord2f(0,t); glVertex3f(math.cos(rad)*33.0, YTEX, math.sin(rad)*33.0)
            glTexCoord2f(1,t); glVertex3f(math.cos(rad)*44.0, YTEX, math.sin(rad)*44.0)
        glEnd()

        for ang in [0, 90, 180, 270]:
            rad = math.radians(ang)
            cx, cz = math.cos(rad), math.sin(rad)
            px, pz = -math.sin(rad), math.cos(rad)
            x0s,z0s = cx*44, cz*44; x1s,z1s = cx*220, cz*220
            glBegin(GL_QUADS); glNormal3f(0,1,0)
            glTexCoord2f(0, 0); glVertex3f(x0s+px*HW,YTEX,z0s+pz*HW)
            glTexCoord2f(1, 0); glVertex3f(x0s-px*HW,YTEX,z0s-pz*HW)
            glTexCoord2f(1,28); glVertex3f(x1s-px*HW,YTEX,z1s-pz*HW)
            glTexCoord2f(0,28); glVertex3f(x1s+px*HW,YTEX,z1s+pz*HW)
            glEnd()

        smat([1,1,1,1],[1,1,1,1],[0.12,0.12,0.12,1], 10)
        glBindTexture(GL_TEXTURE_2D, self.T_curb)
        CW = 0.85

        for R_c in [33.0, 44.0]:
            glBegin(GL_QUAD_STRIP)
            for i in range(0, 363, 3):
                rad = math.radians(i); t = i/20.0; glNormal3f(0,1,0)
                glTexCoord2f(0,t); glVertex3f(math.cos(rad)*(R_c-CW/2), YCURB, math.sin(rad)*(R_c-CW/2))
                glTexCoord2f(1,t); glVertex3f(math.cos(rad)*(R_c+CW/2), YCURB, math.sin(rad)*(R_c+CW/2))
            glEnd()

        for ang in [0, 90, 180, 270]:
            rad = math.radians(ang)
            cx,cz = math.cos(rad), math.sin(rad)
            px,pz = -math.sin(rad), math.cos(rad)
            for side in [HW, -HW]:
                x0s = cx*44+px*side;  z0s = cz*44+pz*side
                x1s = cx*220+px*side; z1s = cz*220+pz*side
                dx = px*CW; dz = pz*CW
                glBegin(GL_QUADS); glNormal3f(0,1,0)
                glTexCoord2f(0, 0); glVertex3f(x0s+dx,YCURB,z0s+dz)
                glTexCoord2f(1, 0); glVertex3f(x0s-dx,YCURB,z0s-dz)
                glTexCoord2f(1,26); glVertex3f(x1s-dx,YCURB,z1s-dz)
                glTexCoord2f(0,26); glVertex3f(x1s+dx,YCURB,z1s+dz)
                glEnd()

        smat([1,1,1,1],[1,1,1,1],[0.07,0.07,0.07,1], 6)
        glBindTexture(GL_TEXTURE_2D, self.T_sidewalk)
        SW = 4.0

        for ang in [0, 90, 180, 270]:
            rad = math.radians(ang)
            cx,cz = math.cos(rad), math.sin(rad)
            px,pz = -math.sin(rad), math.cos(rad)
            for sd in [1, -1]:
                BASE  = HW*sd; OUTER = BASE + SW*sd
                x0s = cx*44+px*BASE;   z0s = cz*44+pz*BASE
                x1s = cx*220+px*BASE;  z1s = cz*220+pz*BASE
                x0e = cx*44+px*OUTER;  z0e = cz*44+pz*OUTER
                x1e = cx*220+px*OUTER; z1e = cz*220+pz*OUTER
                glBegin(GL_QUADS); glNormal3f(0,1,0)
                glTexCoord2f(0, 0); glVertex3f(x0s,YSIDEWALK,z0s)
                glTexCoord2f(1, 0); glVertex3f(x0e,YSIDEWALK,z0e)
                glTexCoord2f(1,28); glVertex3f(x1e,YSIDEWALK,z1e)
                glTexCoord2f(0,28); glVertex3f(x1s,YSIDEWALK,z1s)
                glEnd()

        smat([1,1,1,1],[1,1,1,1],[0.08,0.08,0.08,1], 6)
        glBindTexture(GL_TEXTURE_2D, self.T_zebra)
        for ang in [0, 90, 180, 270]:
            rad = math.radians(ang)
            cx, cz = math.cos(rad), math.sin(rad)
            px, pz = -math.sin(rad), math.cos(rad)
            ZW = HW
            ZL = 9.0
            bx = cx * 47; bz = cz * 47
            glBegin(GL_QUADS); glNormal3f(0, 1, 0)
            glTexCoord2f(0, 0); glVertex3f(bx + px*ZW,            YZEBRA, bz + pz*ZW)
            glTexCoord2f(1, 0); glVertex3f(bx - px*ZW,            YZEBRA, bz - pz*ZW)
            glTexCoord2f(1, 1); glVertex3f(bx - px*ZW + cx*ZL,    YZEBRA, bz - pz*ZW + cz*ZL)
            glTexCoord2f(0, 1); glVertex3f(bx + px*ZW + cx*ZL,    YZEBRA, bz + pz*ZW + cz*ZL)
            glEnd()


    @staticmethod
    def _river_x(z):
        return 18*math.sin(z*0.022) + 7*math.sin(z*0.058 + 1.2)

    def _draw_river_geometry(self, y_offset=0.0, scale_y=1.0):
        glBegin(GL_QUAD_STRIP)
        glNormal3f(0, 1, 0)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            t = i / 55.0
            glTexCoord2f(0, t)
            glVertex3f(x - 10, -0.75 * scale_y + y_offset, i)
            glTexCoord2f(1, t)
            glVertex3f(x + 10, -0.75 * scale_y + y_offset, i)
        glEnd()

    def _river(self):
        RIVER_Y = -0.75

        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
        glDepthMask(GL_FALSE)
        glDisable(GL_TEXTURE_2D)
        glStencilFunc(GL_ALWAYS, 2, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE)
        glBegin(GL_QUAD_STRIP)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            glVertex3f(x - 10, RIVER_Y + 0.02, i)
            glVertex3f(x + 10, RIVER_Y + 0.02, i)
        glEnd()
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)
        glDepthMask(GL_TRUE)
        glEnable(GL_TEXTURE_2D)

        glStencilFunc(GL_EQUAL, 2, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP)

        glPushMatrix()
        glTranslatef(0, 2 * RIVER_Y, 0)
        glScalef(1, -1, 1)
        glFrontFace(GL_CW)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        smat([0.4,0.5,0.3,1],[0.4,0.5,0.3,1],[0,0,0,1], 1)
        glBindTexture(GL_TEXTURE_2D, self.T_grass)
        S = 250.0; R = 16.0
        glBegin(GL_QUADS); glNormal3f(0,-1,0)
        glTexCoord2f(0,0); glVertex3f(-S, 0, -S)
        glTexCoord2f(R,0); glVertex3f( S, 0, -S)
        glTexCoord2f(R,R); glVertex3f( S, 0,  S)
        glTexCoord2f(0,R); glVertex3f(-S, 0,  S)
        glEnd()

        for b in self.center:
            px, pz, h = b['pos'][0], b['pos'][1], b['h']
            fi = b.get('fi', 0)
            Tf = self.T_facade[fi]
            if b['type'] == 'cyl':
                glBindTexture(GL_TEXTURE_2D, Tf)
                smat([0.6,0.7,0.8,1],[0.6,0.7,0.8,1],[0.3,0.3,0.3,1], 30)
                glPushMatrix()
                glTranslatef(px, 0, pz); glRotatef(-90, 1, 0, 0)
                q = gluNewQuadric(); gluQuadricTexture(q, GL_TRUE)
                gluQuadricNormals(q, GLU_SMOOTH)
                gluCylinder(q, b['r'], b['r']*0.88, h, 20, 4)
                glPopMatrix()
            else:
                w = b.get('w', 6); wz = b.get('wz', w)
                smat([0.6,0.7,0.8,1],[0.6,0.7,0.8,1],[0.3,0.3,0.3,1], 30)
                box(px, 0, pz, w, h, wz, Tf, self.T_concrete, rx=w/1.4, ry=h/1.5)

        glDisable(GL_BLEND)
        glFrontFace(GL_CCW)
        glPopMatrix()

        glStencilFunc(GL_ALWAYS, 0, 0xFF)
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP)

        glDisable(GL_TEXTURE_2D)
        smat([0.15,0.12,0.07,1],[0.22,0.17,0.09,1],[0.02,0.02,0.02,1], 3)
        glBegin(GL_QUAD_STRIP); glNormal3f(0,1,0)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            glVertex3f(x - 13, RIVER_Y - 0.05, i)
            glVertex3f(x + 13, RIVER_Y - 0.05, i)
        glEnd()

        smat([0.22,0.18,0.11,1],[0.30,0.24,0.13,1],[0.03,0.03,0.03,1], 3)
        glBegin(GL_QUAD_STRIP); glNormal3f(-0.5, 0.87, 0)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            glVertex3f(x - 10, RIVER_Y, i)
            glVertex3f(x - 13, 0.0, i)
        glEnd()
        glBegin(GL_QUAD_STRIP); glNormal3f(0.5, 0.87, 0)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            glVertex3f(x + 13, 0.0, i)
            glVertex3f(x + 10, RIVER_Y, i)
        glEnd()

        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        smat([0.0, 0.10, 0.35, 1], [0.0, 0.30, 0.70, 1], [0.60, 0.80, 1.0, 1], 110)
        glBindTexture(GL_TEXTURE_2D, self.T_water)
        glColor4f(1, 1, 1, 0.72)
        glBegin(GL_QUAD_STRIP); glNormal3f(0, 1, 0)
        for i in range(-185, 186, 3):
            x = self._river_x(i)
            t = i / 55.0
            glTexCoord2f(0, t); glVertex3f(x - 10, RIVER_Y, i)
            glTexCoord2f(1, t); glVertex3f(x + 10, RIVER_Y, i)
        glEnd()
        glColor4f(1, 1, 1, 1)
        glDisable(GL_BLEND)


    def _center(self):
        for b in self.center:
            px, pz, h = b['pos'][0], b['pos'][1], b['h']
            fi = b.get('fi', 0)
            Tf = self.T_facade[fi]

            if b['type'] == 'cyl':
                smat([1,1,1,1],[1,1,1,1],[0.6,0.6,0.6,1], 80)
                glBindTexture(GL_TEXTURE_2D, Tf)
                glPushMatrix()
                glTranslatef(px, 0, pz); glRotatef(-90, 1, 0, 0)
                q = gluNewQuadric(); gluQuadricTexture(q, GL_TRUE)
                gluQuadricNormals(q, GLU_SMOOTH)
                gluCylinder(q, b['r'], b['r']*0.88, h, 36, 8)
                glBindTexture(GL_TEXTURE_2D, self.T_concrete)
                glTranslatef(0, 0, h)
                gluDisk(gluNewQuadric(), 0, b['r']*0.88, 36, 1)
                glPopMatrix()

            elif b['type'] == 'spire':
                w = b['w']; wz = b.get('wz', w)
                smat([1,1,1,1],[1,1,1,1],[0.55,0.55,0.55,1], 80)
                box(px, 0, pz, w, h, wz, Tf, self.T_concrete,
                    rx=w/1.4, ry=h/1.5)
                smat([1.0,0.88,0.15,1],[1.0,0.75,0.10,1],[1,1,0.5,1], 128)
                glDisable(GL_TEXTURE_2D)
                glPushMatrix()
                glTranslatef(px, h, pz)
                glRotatef(-90, 1, 0, 0)
                q = gluNewQuadric(); gluQuadricNormals(q, GLU_SMOOTH)
                gluCylinder(q, 0.50, 0, 14, 18, 4)
                glPopMatrix()
                glEnable(GL_TEXTURE_2D)

            else:
                w = b.get('w', 6); wz = b.get('wz', w)
                smat([1,1,1,1],[1,1,1,1],[0.55,0.55,0.55,1], 80)
                box(px, 0, pz, w, h, wz, Tf, self.T_concrete,
                    rx=w/1.4, ry=h/1.5)


    def _suburb(self):
        for idx, b in enumerate(self.suburb):
            px, pz = b['pos']
            h, w, wz = b['h'], b['w'], b['wz']
            gy  = b.get('gy', 0)
            rot = b.get('rot', 0)

            glPushMatrix()
            glTranslatef(px, gy, pz)
            glRotatef(rot, 0, 1, 0)

            if gy > 0.05:
                smat([0.45,0.45,0.45,1],[0.50,0.50,0.50,1],[0.08,0.08,0.08,1], 5)
                box(0, -gy, 0, w+0.4, gy, wz+0.4, self.T_concrete, self.T_concrete)

            Tc = self.T_cottage[idx % len(self.T_cottage)]
            smat([1,1,1,1],[1,1,1,1],[0.15,0.15,0.15,1], 8)
            box(0, 0, 0, w, h, wz,
                t_side=Tc, t_top=self.T_concrete,
                t_front=Tc, t_back=Tc,
                rx=1.0, ry=1.0)

            smat([1,1,1,1],[1,1,1,1],[0.08,0.08,0.08,1], 5)
            glBindTexture(GL_TEXTURE_2D, self.T_roof)
            rh = 3.0; hw = w/2 + 0.6; hz = wz/2 + 0.6; py = h + rh

            def tri(v0, v1, v2, n):
                glNormal3fv(n)
                glTexCoord2f(0, 0); glVertex3fv(v0)
                glTexCoord2f(1, 0); glVertex3fv(v1)
                glTexCoord2f(.5, 1); glVertex3fv(v2)

            glBegin(GL_TRIANGLES)
            L  = math.hypot(rh, hz);  L2 = math.hypot(rh, hw)
            tri((-hw,h, hz),( hw,h, hz),(0,py,0),(0, rh/L,  hz/L ))
            tri(( hw,h,-hz),(-hw,h,-hz),(0,py,0),(0, rh/L, -hz/L ))
            tri(( hw,h, hz),( hw,h,-hz),(0,py,0),(rh/L2, hw/L2, 0))
            tri((-hw,h,-hz),(-hw,h, hz),(0,py,0),(-rh/L2,hw/L2, 0))
            glEnd()

            glPopMatrix()


    def _tree(self, x, z, sc):
        glDisable(GL_TEXTURE_2D)
        glPushMatrix(); glTranslatef(x, 0, z); glScalef(sc, sc, sc)
        # Ствол
        smat([0.22,0.10,0.03,1],[0.35,0.16,0.05,1],[0.02,0.02,0.02,1], 3)
        glPushMatrix(); glRotatef(-90, 1, 0, 0)
        q = gluNewQuadric(); gluQuadricNormals(q, GLU_SMOOTH)
        gluCylinder(q, 0.42, 0.30, 5, 8, 3); glPopMatrix()
        # 3 яруса кроны
        for yb, rb in [(4.0, 3.5), (5.6, 2.8), (7.0, 2.1)]:
            smat([0.03,0.30,0.04,1],[0.07,0.50,0.07,1],[0.02,0.07,0.02,1], 9)
            glPushMatrix(); glTranslatef(0, yb, 0); glRotatef(-90, 1, 0, 0)
            q2 = gluNewQuadric(); gluQuadricNormals(q2, GLU_SMOOTH)
            gluCylinder(q2, rb, 0.05, 2.9, 14, 3); glPopMatrix()
        glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    # ── Машины ───────────────────────────────────────────────────────────────

    def _car(self, cx, cz, hdeg, color):
        glDisable(GL_TEXTURE_2D)
        glPushMatrix(); glTranslatef(cx, 0, cz); glRotatef(hdeg, 0, 1, 0)

        r, g, b = color[:3]
        smat(color, color, [0.60, 0.60, 0.60, 1], 80)
        box(0, 0.45, 0, 2.1, 0.85, 4.2, self.T_concrete)
        dc = [r*0.80, g*0.80, b*0.80, 1]
        smat(dc, dc, [0.65, 0.65, 0.65, 1], 105)
        box(0, 1.22, -0.3, 1.72, 0.60, 2.35, self.T_concrete)
        smat([0.45,0.70,0.90,0.6],[0.45,0.70,0.90,0.6],[0.90,0.95,1.0,1], 128)
        box(0, 1.22, -0.3, 1.76, 0.62, 2.38, self.T_concrete)
        smat([0.07,0.07,0.07,1],[0.10,0.10,0.10,1],[0.25,0.25,0.25,1], 16)
        for wx, wz2 in [(-1.1,-1.35),(1.1,-1.35),(-1.1,1.35),(1.1,1.35)]:
            glPushMatrix(); glTranslatef(wx, 0.38, wz2); glRotatef(90, 0, 1, 0)
            q = gluNewQuadric(); gluQuadricNormals(q, GLU_SMOOTH)
            gluCylinder(q, 0.36, 0.36, 0.30, 16, 1)
            gluDisk(gluNewQuadric(), 0, 0.36, 16, 1)
            glTranslatef(0, 0, 0.30)
            gluDisk(gluNewQuadric(), 0, 0.36, 16, 1)
            glPopMatrix()
        smat([1,1,0.7,1],[1,1,0.7,1],[1,1,0.9,1], 128)
        for fx in [-0.75, 0.75]:
            glPushMatrix(); glTranslatef(fx, 0.65, 2.12)
            gluDisk(gluNewQuadric(), 0, 0.22, 12, 1)
            glPopMatrix()

        glPopMatrix()
        glEnable(GL_TEXTURE_2D)

    def _cars(self, dt):
        self.car_angle += dt * 22
        colors = [
            [0.85, 0.12, 0.12, 1],
            [0.12, 0.35, 0.85, 1],
            [0.85, 0.70, 0.08, 1],
            [0.90, 0.90, 0.90, 1],
            [0.08, 0.08, 0.08, 1],
            [0.10, 0.65, 0.20, 1],
        ]
        R = 38.5
        for i, col in enumerate(colors):
            a = math.radians(self.car_angle + i * 60)
            tx = -math.sin(a); tz = math.cos(a)
            hdeg = math.degrees(math.atan2(tx, tz))
            self._car(math.cos(a)*R, math.sin(a)*R, hdeg, col)

    def _frame(self, dt):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)
        glLoadIdentity()
        self.cam.apply()
        self._lighting(dt)
        self._ground()
        self.shadow.draw()
        self._river()
        self._roads()
        self._center()
        self._suburb()
        for x, z, sc in self.trees:
            self._tree(x, z, sc)
        self._cars(dt)


    def run(self):
        while True:
            dt = self.clock.tick(60) / 1000.0
            cycle = False
            for ev in pygame.event.get():
                if ev.type == QUIT:
                    pygame.quit(); sys.exit()
                if ev.type == KEYDOWN:
                    if ev.key == K_ESCAPE:
                        pygame.quit(); sys.exit()
                    if ev.key == K_SPACE:
                        cycle = True
                self.cam.handle_event(ev)
            self.cam.update(dt, None, cycle)
            self._frame(dt)
            pygame.display.flip()


if __name__ == '__main__':
    VirtualCity().run()