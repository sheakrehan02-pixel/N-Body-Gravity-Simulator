import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

G = 1.0
SOFTEN = 1e-6
MAX_BODIES = 32
DROP_MASS = 1.0
DROP_SIZE = 6
PALETTE = ['gold', '#35D0E0', '#FF4D6D', '#8A7BFF', '#7DFFB3', '#FF9F1C', '#E0E0E0', '#FF6BCB']

# Chenciner–Montgomery figure-eight (equal masses, G=1)
_F8_X = 0.97000436
_F8_Y = -0.24308753
_F8_VX = 0.4662036850
_F8_VY = 0.4323657300

PRESETS = {
    'planets': {
        'name': 'Star + 3 planets',
        'masses': np.array([1000.0, 1.0, 1.0, 1.0]),
        'pos': np.array([[0., 0.], [150., 0.], [0., 200.], [-260., 0.]]),
        'vel': np.array([
            [0., 0.],
            [0., np.sqrt(G * 1000.0 / 150)],
            [-np.sqrt(G * 1000.0 / 200), 0.],
            [0., -np.sqrt(G * 1000.0 / 260)],
        ]),
        'dt': 0.05,
        'xlim': (-350.0, 350.0),
        'colors': ['gold', '#35D0E0', '#FF4D6D', '#8A7BFF'],
        'sizes': [12, 6, 6, 6],
    },
    'figure8': {
        'name': 'Figure-eight (3-body)',
        'masses': np.array([1.0, 1.0, 1.0]),
        'pos': np.array([
            [_F8_X, _F8_Y],
            [-_F8_X, -_F8_Y],
            [0.0, 0.0],
        ]),
        'vel': np.array([
            [_F8_VX, _F8_VY],
            [_F8_VX, _F8_VY],
            [-2 * _F8_VX, -2 * _F8_VY],
        ]),
        'dt': 0.001,
        'xlim': (-2.0, 2.0),
        'colors': ['#35D0E0', '#FF4D6D', '#F4D35E'],
        'sizes': [8, 8, 8],
    },
}

active = 'planets'
cfg = PRESETS[active]
masses = cfg['masses'].copy()
pos = cfg['pos'].copy()
vel = cfg['vel'].copy()
dt = cfg['dt']
body_colors = list(cfg['colors'])
body_sizes = list(cfg['sizes'])


def accel(pos):
    acc = np.zeros_like(pos)
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i != j:
                r = pos[j] - pos[i]
                d = np.hypot(*r) + SOFTEN
                acc[i] += G * masses[j] * r / d**3
    return acc


def total_energy(pos, vel):
    ke = 0.5 * np.sum(masses * np.sum(vel**2, axis=1))
    pe = 0.0
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            d = np.hypot(*(pos[j] - pos[i])) + SOFTEN
            pe -= G * masses[i] * masses[j] / d
    return ke + pe


trails = [[p.copy()] for p in pos]
acc = accel(pos)
E0 = total_energy(pos, vel)

fig, ax = plt.subplots(figsize=(7, 7))
fig.set_facecolor('black')
ax.set_facecolor('black')
ax.set_xlim(*cfg['xlim'])
ax.set_ylim(*cfg['xlim'])
ax.set_aspect('equal')
ax.axis('off')

pts = [ax.plot([], [], 'o', color=PALETTE[k % len(PALETTE)], ms=6)[0] for k in range(MAX_BODIES)]
lines = [ax.plot([], [], '-', color=PALETTE[k % len(PALETTE)], lw=1, alpha=0.5)[0] for k in range(MAX_BODIES)]
energy_text = ax.text(
    0.02, 0.98, '', transform=ax.transAxes, ha='left', va='top',
    color='white', fontsize=10, family='monospace',
)
hint_text = ax.text(
    0.98, 0.02, 'click: drop body · 1 planets · 8 figure-eight',
    transform=ax.transAxes, ha='right', va='bottom',
    color='#888888', fontsize=8, family='monospace',
)


def sync_artists():
    n = len(masses)
    for i in range(MAX_BODIES):
        if i < n:
            pts[i].set_color(body_colors[i])
            pts[i].set_markersize(body_sizes[i])
            lines[i].set_color(body_colors[i])
            pts[i].set_data([pos[i, 0]], [pos[i, 1]])
            trail = np.array(trails[i][-400:])
            lines[i].set_data(trail[:, 0], trail[:, 1])
            pts[i].set_visible(True)
            lines[i].set_visible(True)
        else:
            pts[i].set_data([], [])
            lines[i].set_data([], [])
            pts[i].set_visible(False)
            lines[i].set_visible(False)


def apply_preset(name):
    global active, cfg, masses, pos, vel, dt, trails, acc, E0, body_colors, body_sizes
    active = name
    cfg = PRESETS[name]
    masses = cfg['masses'].copy()
    pos = cfg['pos'].copy()
    vel = cfg['vel'].copy()
    dt = cfg['dt']
    body_colors = list(cfg['colors'])
    body_sizes = list(cfg['sizes'])
    trails = [[p.copy()] for p in pos]
    acc = accel(pos)
    E0 = total_energy(pos, vel)
    lim = cfg['xlim']
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    sync_artists()


def add_body(x, y):
    """Drop a new body at rest at (x, y)."""
    global masses, pos, vel, trails, acc, E0, body_colors, body_sizes
    if len(masses) >= MAX_BODIES:
        return
    masses = np.append(masses, DROP_MASS)
    pos = np.vstack([pos, [x, y]])
    vel = np.vstack([vel, [0.0, 0.0]])
    trails.append([np.array([x, y])])
    color = PALETTE[len(body_colors) % len(PALETTE)]
    body_colors.append(color)
    body_sizes.append(DROP_SIZE)
    acc = accel(pos)
    E0 = total_energy(pos, vel)  # re-baseline after the discontinuous insert
    sync_artists()


def on_key(event):
    if event.key == '1':
        apply_preset('planets')
    elif event.key == '8':
        apply_preset('figure8')


def on_click(event):
    if event.inaxes != ax or event.xdata is None or event.ydata is None:
        return
    if event.button != 1:  # left click only
        return
    add_body(event.xdata, event.ydata)


fig.canvas.mpl_connect('key_press_event', on_key)
fig.canvas.mpl_connect('button_press_event', on_click)
apply_preset(active)


def update(_):
    global pos, vel, acc
    steps = 8 if active == 'figure8' else 1
    for _ in range(steps):
        vhalf = vel + 0.5 * acc * dt          # velocity Verlet
        pos = pos + vhalf * dt
        acc = accel(pos)
        vel = vhalf + 0.5 * acc * dt
    for i in range(len(pos)):
        trails[i].append(pos[i].copy())
        t = np.array(trails[i][-400:])
        pts[i].set_data([pos[i, 0]], [pos[i, 1]])
        lines[i].set_data(t[:, 0], t[:, 1])
    E = total_energy(pos, vel)
    dE = (E - E0) / abs(E0) if E0 != 0 else 0.0
    energy_text.set_text(
        f'{cfg["name"]}  ·  N={len(masses)}\nE = {E:.6f}\nΔE/E₀ = {dE:+.2e}'
    )
    return pts + lines + [energy_text, hint_text]


anim = FuncAnimation(fig, update, frames=3000, interval=20, blit=True)
plt.show()
