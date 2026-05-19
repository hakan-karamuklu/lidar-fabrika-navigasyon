"""
Fabrika Üretim Hattı — Otonom Malzeme Taşıma Robotu
LiDAR Tabanlı Otonom Navigasyon | Sensör Füzyonu | EKF | APF
Jupyter / Kaggle / Colab — tek hücrede çalışır.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

np.random.seed(7)

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 1 — ORTAM: FABRİKA ÜRETİM HATTI (22x18 m)
# Senaryo: Robot, hammadde deposundan (sol-alt) üretim çıkışına (sağ-üst)
#          malzeme taşır. Ortamda makine gövdeleri, bant arkaları,
#          elektrik panoları ve sütunlar engel oluşturur.
# ══════════════════════════════════════════════════════════════════════════════

ENV_W  = 22.0
ENV_H  = 18.0
START  = np.array([1.5, 1.5])
GOAL   = np.array([20.0, 16.0])
GOAL_R = 0.5

# 13 engel — (merkez_x, merkez_y, yarıçap)
# Fabrika elemanları: büyük makineler(r=1.1), bantlar(r=0.7), panolar(r=0.5), sütunlar(r=0.4)
OBSTACLES = [
    ( 4.0,  2.5,  0.7),   #  1 — üretim bandı başı
    ( 4.0,  6.0,  1.1),   #  2 — büyük torna makinesi
    ( 4.0, 10.5,  0.7),   #  3 — elektrik panosu
    ( 4.0, 14.5,  0.5),   #  4 — sütun
    ( 8.5,  4.0,  1.1),   #  5 — freze makinesi
    ( 8.5,  9.0,  0.8),   #  6 — konveyör bant dirseği
    ( 8.5, 13.5,  1.1),   #  7 — kaynak robotu
    (13.0,  3.0,  0.5),   #  8 — sütun
    (13.0,  7.5,  0.9),   #  9 — CNC tezgahı
    (13.0, 12.0,  1.1),   # 10 — büyük pres makinesi
    (13.0, 16.0,  0.5),   # 11 — sütun
    (17.5,  6.0,  0.8),   # 12 — montaj istasyonu
    (17.5, 11.5,  0.9),   # 13 — kalite kontrol ünitesi
]

ROBOT_R  = 0.3
WHEEL_B  = 0.4
MAX_V    = 0.5
MAX_W    = 1.2
DT       = 0.1

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 2 — LiDAR SİMÜLASYONU
# ══════════════════════════════════════════════════════════════════════════════

N_BEAMS    = 240       # 1.5° çözünürlük
MAX_RANGE  = 8.0
LIDAR_STD  = 0.05


def cast_ray(pos, theta, beam_a):
    aa = theta + beam_a
    dx, dy = np.cos(aa), np.sin(aa)
    md = MAX_RANGE

    for tx in ([( ENV_W - pos[0])/dx] if dx > 1e-9 else
               [(-pos[0]       )/dx] if dx < -1e-9 else []):
        if 0 < tx < md:
            yh = pos[1] + tx*dy
            if 0 <= yh <= ENV_H:
                md = tx

    for ty in ([(ENV_H - pos[1])/dy] if dy > 1e-9 else
               [(-pos[1]       )/dy] if dy < -1e-9 else []):
        if 0 < ty < md:
            xh = pos[0] + ty*dx
            if 0 <= xh <= ENV_W:
                md = ty

    for ox, oy, r in OBSTACLES:
        fx, fy = pos[0]-ox, pos[1]-oy
        b = 2*(fx*dx + fy*dy)
        c = fx**2 + fy**2 - r**2
        disc = b**2 - 4*c
        if disc >= 0:
            for t in [(-b - disc**0.5)/2, (-b + disc**0.5)/2]:
                if 1e-4 < t < md:
                    md = t
    return md


def lidar_scan(pos, theta):
    angles = np.linspace(0, 2*np.pi, N_BEAMS, endpoint=False)
    raw    = np.array([cast_ray(pos, theta, a) for a in angles])
    noisy  = np.clip(raw + np.random.normal(0, LIDAR_STD, raw.shape), 0, MAX_RANGE)
    return angles, raw, noisy


def obs_points(pos, theta, noisy):
    angles  = np.linspace(0, 2*np.pi, N_BEAMS, endpoint=False)
    mask    = noisy < MAX_RANGE*0.95
    aa      = angles[mask] + theta
    return np.column_stack([pos[0] + noisy[mask]*np.cos(aa),
                            pos[1] + noisy[mask]*np.sin(aa)])


def cluster(pts, eps=0.8, minsamp=3):
    if len(pts) == 0:
        return []
    clusters, vis = [], np.zeros(len(pts), bool)
    for i in range(len(pts)):
        if vis[i]: continue
        nb = np.where(np.linalg.norm(pts - pts[i], axis=1) < eps)[0]
        if len(nb) >= minsamp:
            vis[nb] = True
            clusters.append(pts[nb].mean(0))
    return clusters

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 3 — IMU + ENKODER
# ══════════════════════════════════════════════════════════════════════════════

def imu_measure(v, w):
    return (v  + np.random.normal(0, 0.05*DT),
            w  + 0.005 + np.random.normal(0, 0.02))

def enc_measure(v, w):
    vr = v + (WHEEL_B/2)*w + np.random.normal(0, 0.02)
    vl = v - (WHEEL_B/2)*w + np.random.normal(0, 0.02)
    return (vr+vl)/2, (vr-vl)/WHEEL_B

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 4 — GENİŞLETİLMİŞ KALMAN FİLTRESİ (EKF)
# Durum: [x, y, θ]   Kontrol: [v, w]
# ══════════════════════════════════════════════════════════════════════════════

Q = np.diag([0.01, 0.01, 0.005])


def norm_a(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def f_motion(x, v, w):
    t = x[2]
    if abs(w) < 1e-6:
        return np.array([x[0]+v*np.cos(t)*DT, x[1]+v*np.sin(t)*DT, norm_a(t)])
    r = v/w
    return np.array([x[0]+r*(np.sin(t+w*DT)-np.sin(t)),
                     x[1]+r*(-np.cos(t+w*DT)+np.cos(t)),
                     norm_a(t+w*DT)])


def jac_F(x, v, w):
    t, F = x[2], np.eye(3)
    if abs(w) < 1e-6:
        F[0,2] = -v*np.sin(t)*DT
        F[1,2] =  v*np.cos(t)*DT
    else:
        r = v/w
        F[0,2] = r*(np.cos(t+w*DT)-np.cos(t))
        F[1,2] = r*(np.sin(t+w*DT)-np.sin(t))
    return F


class EKF:
    def __init__(self, s0):
        self.x = s0.astype(float).copy()
        self.P = np.eye(3)*0.1

    def predict(self, v, w):
        F = jac_F(self.x, v, w)
        self.x = f_motion(self.x, v, w)
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        H = np.array([[1,0,0],[0,1,0]], float)
        R = np.diag([0.10, 0.10])
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ (z - self.x[:2])
        self.x[2] = norm_a(self.x[2])
        self.P = (np.eye(3) - K @ H) @ self.P

    def get(self): return self.x.copy()

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 5 — NAVİGASYON: YAPAY POTANSİYEL ALAN (APF) + DEAD RECKONING
# ══════════════════════════════════════════════════════════════════════════════

K_ATT, K_REP, D_SAFE = 1.5, 3.5, 1.6


def apf_cmd(state, clusters=None):
    pos, t = state[:2], state[2]
    dg   = np.linalg.norm(GOAL - pos)
    fatt = K_ATT * (GOAL-pos) / max(dg,1e-3) * min(dg, 2.0)

    frep = np.zeros(2)
    obs  = [(ox,oy) for ox,oy,_ in OBSTACLES]
    if clusters:
        obs += [(c[0],c[1]) for c in clusters]
    for ox,oy in obs:
        d = pos - np.array([ox,oy])
        dn = max(np.linalg.norm(d), ROBOT_R+0.01)
        if dn < D_SAFE:
            frep += K_REP*(1/dn - 1/D_SAFE)/dn**2 * d/dn

    ft  = fatt + frep
    da  = np.arctan2(ft[1], ft[0])
    err = norm_a(da - t)
    v   = np.clip(MAX_V*np.cos(err)*min(dg,1.0), 0, MAX_V)
    w   = np.clip(2.0*err, -MAX_W, MAX_W)
    return v, w


class DeadReckoning:
    def __init__(self, s0):
        self.s = s0.astype(float).copy()
    def update(self, v, w):
        t = self.s[2]
        if abs(w) < 1e-6:
            self.s[0] += v*np.cos(t)*DT
            self.s[1] += v*np.sin(t)*DT
        else:
            r = v/w
            self.s[0] += r*(np.sin(t+w*DT)-np.sin(t))
            self.s[1] += r*(-np.cos(t+w*DT)+np.cos(t))
            self.s[2] += w*DT
        self.s[2] = norm_a(self.s[2])
        return self.s.copy()

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 6 — SİMÜLASYON DÖNGÜSÜ
# ══════════════════════════════════════════════════════════════════════════════

def run(max_steps=3000):
    print("="*58)
    print("  Fabrika Malzeme Taşıma — Otonom Navigasyon Simülasyonu")
    print("="*58)
    s0 = np.array([START[0], START[1], 0.2])
    ekf = EKF(s0); dr = DeadReckoning(s0)
    rs  = s0.copy()

    tp, ep, dp = [s0[:2].copy()], [s0[:2].copy()], [s0[:2].copy()]
    ths, ts    = [s0[2]], [0.0]
    vlog, wlog = [], []
    lidar_log  = []

    print(f"  Başlangıç : {START}  →  Hedef: {GOAL}")
    print(f"  Engel sayısı: {len(OBSTACLES)}  |  Ortam: {ENV_W}x{ENV_H} m")
    print("-"*58)

    for step in range(1, max_steps+1):
        angs, raw, noisy = lidar_scan(rs[:2], rs[2])
        pts  = obs_points(rs[:2], rs[2], noisy)
        clus = cluster(pts)

        vc, wc = apf_cmd(ekf.get(), clus)

        # Gerçek hareket
        rs = f_motion(rs, vc, wc)

        # Sensör ölçümleri
        vi, wi = imu_measure(vc, wc)
        ve, we = enc_measure(vc, wc)
        vf, wf = 0.5*vi+0.5*ve, 0.5*wi+0.5*we

        ekf.predict(vf, wf)
        ekf.update(rs[:2] + np.random.normal(0, 0.08, 2))
        dr.update(ve, we)

        ts.append(step*DT)
        tp.append(rs[:2].copy()); ep.append(ekf.get()[:2].copy())
        dp.append(dr.s[:2].copy()); ths.append(rs[2])
        vlog.append(vc); wlog.append(wc)

        if step % 10 == 0:
            lidar_log.append({
                'pos': rs[:2].copy(), 'theta': rs[2],
                'angles': angs, 'raw': raw, 'noisy': noisy,
                'pts': pts,
            })

        if np.linalg.norm(GOAL - rs[:2]) < GOAL_R:
            print(f"\n  ✓ Hedefe ulaşıldı! Adım: {step} | Süre: {step*DT:.1f}s")
            break
        if step % 200 == 0:
            d = np.linalg.norm(GOAL - rs[:2])
            print(f"  Adım {step:4d} | ({rs[0]:.2f}, {rs[1]:.2f}) | Hedefe: {d:.2f}m")
    else:
        print(f"\n  Max adım ({max_steps}) doldu.")

    print("-"*58)
    return {
        'tp': np.array(tp), 'ep': np.array(ep), 'dp': np.array(dp),
        'ts': np.array(ts), 'ths': np.array(ths),
        'vlog': np.array(vlog), 'wlog': np.array(wlog),
        'lidar_log': lidar_log, 'steps': step,
    }

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 7 — GÖRSELLEŞTİRME (5 Grafik)
# ══════════════════════════════════════════════════════════════════════════════

OUT = 'outputs'
os.makedirs(OUT, exist_ok=True)

C_T='#27AE60'; C_E='#2980B9'; C_D='#C0392B'
C_O='#2C3E50'; C_L='#E67E22'; C_F='#8E44AD'

plt.rcParams.update({'font.family':'DejaVu Sans',
                     'axes.titlesize':13,'axes.labelsize':11,
                     'legend.fontsize':9,'figure.dpi':130})


def draw_factory(ax):
    """Fabrika ortamını çiz: zemin, makineler, engel etiketleri."""
    ax.set_facecolor('#F4F6F7')
    ax.add_patch(patches.Rectangle((0,0), ENV_W, ENV_H,
                 lw=2.5, ec='#2C3E50', fc='#EBF5FB', zorder=0))
    # Üretim bandı çizgileri (dekoratif)
    for y in np.arange(3, ENV_H, 3):
        ax.axhline(y, color='#D5D8DC', lw=0.6, ls='--', zorder=1)
    for x in np.arange(4, ENV_W, 4.5):
        ax.axvline(x, color='#D5D8DC', lw=0.6, ls='--', zorder=1)

    makine_isimleri = [
        'Bant-1','Torna','E.Pano','Sütun-A',
        'Freze','Konv.','Kaynak','Sütun-B',
        'CNC','Pres','Sütun-C','Montaj','K.Kont.'
    ]
    for i,(ox,oy,r) in enumerate(OBSTACLES):
        renk = '#1A5276' if r >= 1.0 else ('#2E4057' if r >= 0.7 else '#566573')
        ax.add_patch(plt.Circle((ox,oy), r, color=renk, alpha=0.88, zorder=2))
        ax.text(ox, oy, makine_isimleri[i], ha='center', va='center',
                color='white', fontsize=6.5, fontweight='bold', zorder=3)

    ax.set_xlim(-0.5, ENV_W+0.5); ax.set_ylim(-0.5, ENV_H+0.5)
    ax.set_aspect('equal'); ax.grid(False)


# ── Grafik 1: Ortam Haritası ─────────────────────────────────────────────────
def plot1():
    fig, ax = plt.subplots(figsize=(10,8))
    draw_factory(ax)
    ax.plot(*START,'*',ms=18,color='#F1C40F',mec='k',zorder=6,label='Başlangıç (Depo)')
    ax.plot(*GOAL, '*',ms=18,color='#E74C3C',mec='k',zorder=6,label='Hedef (Üretim Çıkışı)')
    # Açıklama kutuları
    ax.annotate('Hammadde\nDeposu', START, xytext=(START[0]+1.5, START[1]+1.2),
                fontsize=8, color='#7D6608',
                arrowprops=dict(arrowstyle='->', color='#7D6608', lw=1.2))
    ax.annotate('Ürün\nÇıkışı', GOAL, xytext=(GOAL[0]-3.5, GOAL[1]-1.5),
                fontsize=8, color='#922B21',
                arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.2))
    ax.set_title('Ortam Haritası — Fabrika Üretim Hattı (13 Engel, 22×18 m)',
                 fontweight='bold', pad=10)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.legend(loc='upper left', framealpha=0.9)
    p = f'{OUT}/output_1_environment.png'
    plt.tight_layout(); plt.savefig(p); plt.close(); print(f'  [✓] {p}')


# ── Grafik 2: Robot Yol Planı ────────────────────────────────────────────────
def plot2(log):
    tp,ep,dp = log['tp'],log['ep'],log['dp']
    fig, ax  = plt.subplots(figsize=(10,8))
    draw_factory(ax)
    ax.plot(dp[:,0],dp[:,1],color=C_D,lw=1.4,ls=':' ,label='Dead Reckoning',zorder=3)
    ax.plot(ep[:,0],ep[:,1],color=C_E,lw=1.8,ls='--',label='EKF Tahmini',   zorder=4)
    ax.plot(tp[:,0],tp[:,1],color=C_T,lw=2.5,        label='Gerçek Yol',    zorder=5)
    step = max(1, len(tp)//14)
    for i in range(0, len(tp)-1, step):
        ax.annotate('', xy=tp[i+1], xytext=tp[i],
                    arrowprops=dict(arrowstyle='->', color=C_T, lw=1.4))
    ax.plot(*START,'*',ms=18,color='#F1C40F',mec='k',zorder=7,label='Başlangıç')
    ax.plot(*GOAL ,'*',ms=18,color=C_D,      mec='k',zorder=7,label='Hedef')
    ax.set_title('Robot Yol Planı — Gerçek / EKF Tahmini / Dead Reckoning',
                 fontweight='bold', pad=10)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.legend(loc='upper left', framealpha=0.9)
    p = f'{OUT}/output_2_paths.png'
    plt.tight_layout(); plt.savefig(p); plt.close(); print(f'  [✓] {p}')


# ── Grafik 3: LiDAR Görselleştirme ───────────────────────────────────────────
def plot3(log):
    if not log['lidar_log']:
        print('  [!] LiDAR verisi yok'); return
    e    = log['lidar_log'][len(log['lidar_log'])//2]
    rp,rt= e['pos'], e['theta']
    angs,raw,noisy = e['angles'], e['raw'], e['noisy']
    mask = noisy < MAX_RANGE*0.95
    aa   = angs + rt
    rx,ry = rp[0]+raw*np.cos(aa),   rp[1]+raw*np.sin(aa)
    nx,ny = rp[0]+noisy*np.cos(aa), rp[1]+noisy*np.sin(aa)

    fig, axes = plt.subplots(1,2,figsize=(15,7))
    fig.suptitle('LiDAR Sensör Görselleştirmesi — Ham Veri vs Filtrelenmiş Engel Noktaları',
                 fontsize=14, fontweight='bold')

    for ax,(xs,ys),filt,title,col in [
        (axes[0],(rx,ry),False,'Ham LiDAR Verisi (240 ışın)',C_L),
        (axes[1],(nx,ny),True ,'Filtrelenmiş Engel Noktaları',C_F),
    ]:
        ax.set_facecolor('#0D1117'); ax.set_aspect('equal')
        if filt:
            ax.scatter(nx[mask],ny[mask],s=7,c=C_F,alpha=0.85,label='Engel noktası')
        else:
            for i in range(0,len(angs),3):
                ax.plot([rp[0],xs[i]],[rp[1],ys[i]],color='#1C2833',lw=0.4,alpha=0.7)
            ax.scatter(xs,ys,s=4,c=col,alpha=0.9,label='Ham LiDAR noktası')
        for ox,oy,r in OBSTACLES:
            ax.add_patch(plt.Circle((ox,oy),r,color='#34495E',alpha=0.55))
        ax.add_patch(plt.Circle(rp,0.35,color='#F1C40F',zorder=5))
        ax.plot(*rp,'w+',ms=11,zorder=6)
        ax.add_patch(patches.Rectangle((0,0),ENV_W,ENV_H,
                     lw=1.5,ec='#5D6D7E',fc='none'))
        ax.set_xlim(-0.5,ENV_W+0.5); ax.set_ylim(-0.5,ENV_H+0.5)
        ax.set_title(title,color='white',fontsize=11)
        ax.set_xlabel('X [m]',color='white'); ax.set_ylabel('Y [m]',color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#111',labelcolor='white',loc='upper right')
        ax.grid(True,color='#1C2833',ls='--',alpha=0.5)

    p = f'{OUT}/output_3_lidar.png'
    plt.tight_layout(); plt.savefig(p,facecolor='#0D1117'); plt.close(); print(f'  [✓] {p}')


# ── Grafik 4: Lokalizasyon Zaman Serisi ──────────────────────────────────────
def plot4(log):
    t,tp,ep,dp,ths = log['ts'],log['tp'],log['ep'],log['dp'],log['ths']
    fig, axes = plt.subplots(3,1,figsize=(13,10),sharex=True)
    fig.suptitle('Lokalizasyon Sonuçları — x(t), y(t), θ(t) Zaman Serileri',
                 fontsize=14, fontweight='bold')
    rows = [
        ('x(t) [m]',   tp[:,0], ep[:,0], dp[:,0]),
        ('y(t) [m]',   tp[:,1], ep[:,1], dp[:,1]),
        ('θ(t) [rad]', ths,     None,    None),
    ]
    for ax,(lbl,ty,ey,dy) in zip(axes,rows):
        ax.plot(t,ty,color=C_T,lw=2.2,label='Gerçek')
        if ey is not None:
            ax.plot(t,ey,color=C_E,lw=1.6,ls='--',label='EKF Tahmini')
        if dy is not None:
            ax.plot(t,dy,color=C_D,lw=1.2,ls=':' ,label='Dead Reckoning')
        ax.set_ylabel(lbl); ax.legend(loc='upper left')
        ax.grid(True,ls='--',alpha=0.4)
    axes[-1].set_xlabel('Zaman [s]')
    p = f'{OUT}/output_4_localization.png'
    plt.tight_layout(); plt.savefig(p); plt.close(); print(f'  [✓] {p}')


# ── Grafik 5: Hata Analizi ───────────────────────────────────────────────────
def plot5(log):
    t,tp,ep,dp = log['ts'],log['tp'],log['ep'],log['dp']
    ee = np.linalg.norm(tp-ep,axis=1)
    de = np.linalg.norm(tp-dp,axis=1)
    er = np.sqrt(np.mean(ee**2)); dr_r = np.sqrt(np.mean(de**2))
    em = np.mean(np.abs(ee));     dm   = np.mean(np.abs(de))

    fig, axes = plt.subplots(2,1,figsize=(13,9))
    fig.suptitle('Hata Analizi — EKF vs Dead Reckoning', fontsize=14, fontweight='bold')

    axes[0].plot(t,ee,color=C_E,lw=2,
                 label=f'EKF   RMSE={er:.4f} m  MAE={em:.4f} m')
    axes[0].plot(t,de,color=C_D,lw=1.5,ls='--',
                 label=f'DR    RMSE={dr_r:.4f} m  MAE={dm:.4f} m')
    axes[0].fill_between(t,ee,color=C_E,alpha=0.12)
    axes[0].fill_between(t,de,color=C_D,alpha=0.10)
    axes[0].set_ylabel('Anlık Konum Hatası [m]')
    axes[0].set_xlabel('Zaman [s]')
    axes[0].set_title('Zaman Boyunca Konum Hatası')
    axes[0].legend(); axes[0].grid(True,ls='--',alpha=0.4)

    axes[1].fill_between(t,np.cumsum(ee)*DT,color=C_E,alpha=0.35,label='EKF kümülatif')
    axes[1].fill_between(t,np.cumsum(de)*DT,color=C_D,alpha=0.28,label='DR kümülatif')
    axes[1].plot(t,np.cumsum(ee)*DT,color=C_E,lw=1.8)
    axes[1].plot(t,np.cumsum(de)*DT,color=C_D,lw=1.5)
    axes[1].set_ylabel('Kümülatif Hata [m·s]')
    axes[1].set_xlabel('Zaman [s]')
    axes[1].set_title('Kümülatif Hata Birikimi')
    axes[1].legend(); axes[1].grid(True,ls='--',alpha=0.4)

    p = f'{OUT}/output_5_error.png'
    plt.tight_layout(); plt.savefig(p); plt.close(); print(f'  [✓] {p}')

    improv = (1 - er/dr_r)*100 if dr_r > 0 else 0
    print(f'\n  ── Hata Özeti ──────────────────────────────────')
    print(f'  EKF → RMSE: {er:.4f} m  |  MAE: {em:.4f} m')
    print(f'  DR  → RMSE: {dr_r:.4f} m  |  MAE: {dm:.4f} m')
    print(f'  EKF iyileşme: %{improv:.1f} daha iyi (DR\'ye göre)')
    return er, dr_r, em, dm

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 8 — ÇALIŞTIR
# ══════════════════════════════════════════════════════════════════════════════

log = run(max_steps=3000)

print('\n  ── Grafikler Üretiliyor ──────────────────────────')
plot1()
plot2(log)
plot3(log)
plot4(log)
er, dr_r, em, dm = plot5(log)

print('\n' + '='*58)
print(f'  Toplam adım : {log["steps"]}  |  Süre: {log["steps"]*DT:.1f}s')
print(f'  Son gerçek  : ({log["tp"][-1,0]:.2f}, {log["tp"][-1,1]:.2f})')
print(f'  Son EKF     : ({log["ep"][-1,0]:.2f}, {log["ep"][-1,1]:.2f})')
print(f'  Çıktılar    : {OUT}/ klasöründe')
print('='*58)
