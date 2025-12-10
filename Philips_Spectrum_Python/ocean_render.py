"""
phillips_ocean.py
Render and animate an ocean surface using the Phillips spectrum.

Requirements:
    pip install numpy matplotlib

Optional (for saving MP4):
    - ffmpeg installed and in PATH

Usage:
    python phillips_ocean.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D  # registers the 3D projection
from numpy.fft import fft2, ifft2, fftshift, ifftshift

# -------------------------
# Parameters (tweak these)
# -------------------------
g = 9.81                       # gravity (m/s^2)
N = 128                        # grid resolution (NxN)
L = 100.0                      # domain size in meters (side length)
A = 3e-3                       # Phillips spectrum amplitude constant
wind_speed = 12.0              # wind speed (m/s)
wind_dir = np.array([1.0, 0.2])# wind direction vector
wind_dir = wind_dir / np.linalg.norm(wind_dir)
small_wave_damping = 0.0006    # small-scale damping (meters^-1)
height_scale = 6.0             # visual scale factor of heights
seed = 42                      # RNG seed for reproducibility

# Animation parameters
FPS = 24
DURATION = 10.0                # seconds of animation
NUM_FRAMES = int(FPS * DURATION)
TIME_SCALE = 1.0               # multiply time to speed up/slow down animation

# Plotting downsample for performance when plotting surface
PLOT_MAX = 120  # maximum resolution to plot (if N > PLOT_MAX we downsample for plotting)

# -------------------------
# Derived arrays
# -------------------------
dx = L / N
# wave-number grids (rad/m)
kx = (2.0 * np.pi) * (np.fft.fftfreq(N, d=dx))
ky = (2.0 * np.pi) * (np.fft.fftfreq(N, d=dx))
Kx, Ky = np.meshgrid(kx, ky)
K = np.sqrt(Kx**2 + Ky**2)
K2 = K**2 + 1e-20  # avoid divide by zero

# spatial coordinates for plotting
x = np.linspace(-L / 2, L / 2, N)
y = np.linspace(-L / 2, L / 2, N)
X, Y = np.meshgrid(x, y)

# -------------------------
# Phillips spectrum
# -------------------------
def phillips_spectrum(kx, ky, wind_dir, wind_speed, A, g, small_wave_damping):
    """
    Vectorized Phillips spectrum P(k) for each (kx, ky).
    """
    k = np.sqrt(kx**2 + ky**2)
    # projection of k onto wind direction
    k_dot_w = (kx * wind_dir[0] + ky * wind_dir[1])
    # Lp = wind speed squared / g (largest scale from wind)
    Lp = wind_speed**2 / g
    kL = k * Lp
    # Base Phillips formula with exponential cutoff for small k and damping for high k
    # P(k) = A * exp(-1/(kL)^2) * (k·w)^2 / k^4
    # Add small damping and prevent negative components for waves moving opposite wind
    with np.errstate(divide='ignore', invalid='ignore'):
        ph = A * np.exp(-1.0 / (kL**2 + 1e-30)) * (k_dot_w**2) / (k**4 + 1e-30)
    # suppress waves moving opposite the wind
    ph *= np.where(k_dot_w < 0.0, 0.0, 1.0)
    # small-scale damping (more realistic small-wavelength suppression)
    ph *= np.exp(-k**2 * small_wave_damping**2)
    # remove singularity at k==0
    ph[k==0] = 0.0
    return ph

# -------------------------
# Sample h0(k)
# -------------------------
def generate_h0(Kx, Ky, wind_dir, wind_speed, A, g, small_wave_damping, seed=None):
    """
    Generate h0(k) complex Gaussian field with variance P(k).
    """
    if seed is not None:
        np.random.seed(seed)
    P = phillips_spectrum(Kx, Ky, wind_dir, wind_speed, A, g, small_wave_damping)
    # Real and imaginary parts ~ N(0, P/2)
    xi_r = np.random.normal(size=P.shape)
    xi_i = np.random.normal(size=P.shape)
    h0 = (1.0 / np.sqrt(2.0)) * (xi_r + 1j * xi_i) * np.sqrt(P + 0j)
    return h0

# -------------------------
# Dispersion relation
# -------------------------
def dispersion(K):
    """
    Deep-water dispersion omega(k) = sqrt(g * k)
    K in rad/m
    """
    # for k==0, omega=0
    return np.sqrt(np.maximum(0.0, g * K))

# -------------------------
# Evolve h(k,t)
# -------------------------
def h_of_k_t(h0, Kx, Ky, t):
    """
    Linear wave evolution:
    h(k, t) = h0(k) * exp(i * omega * t) + conj(h0(-k)) * exp(-i * omega * t)
    """
    K = np.sqrt(Kx**2 + Ky**2)
    omega = dispersion(K)
    # conj(h0(-k)) is the flip of h0 with conjugation
    # flip both axes (equivalent to k -> -k in frequency grid)
    h0_minus = np.conj(np.flipud(np.fliplr(h0)))
    # compute time-evolved spectrum
    hkt = h0 * np.exp(1j * omega * t) + h0_minus * np.exp(-1j * omega * t)
    return hkt

# -------------------------
# Heightfield from spectrum
# -------------------------
def heightfield_from_hk(h_k_t):
    """
    Convert Fourier-domain heights to real-space heightfield via inverse FFT.
    Note: we use ifftshift before ifft2 because we created h_k_t in unshifted k-space ordering.
    """
    # inverse FFT -> real heights
    h_spatial = np.real(ifft2(ifftshift(h_k_t)))
    return h_spatial

# -------------------------
# Normals (approx)
# -------------------------
def compute_normals(H, dx):
    """
    Compute normals from heightfield H using central differences.
    Returns normal vectors Nx, Ny, Nz arrays (same shape as H).
    """
    dzdx = np.zeros_like(H)
    dzdy = np.zeros_like(H)
    # central differences (interior)
    dzdx[1:-1, :] = (H[2:, :] - H[:-2, :]) / (2.0 * dx)
    dzdy[:, 1:-1] = (H[:, 2:] - H[:, :-2]) / (2.0 * dx)
    # forward/backward for edges
    dzdx[0, :] = (H[1, :] - H[0, :]) / dx
    dzdx[-1, :] = (H[-1, :] - H[-2, :]) / dx
    dzdy[:, 0] = (H[:, 1] - H[:, 0]) / dx
    dzdy[:, -1] = (H[:, -1] - H[:, -2]) / dx
    # normal vector (nx, ny, nz) proportional to (-dzdx, -dzdy, 1)
    nx = -dzdx
    ny = -dzdy
    nz = np.ones_like(H)
    # normalize
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nx /= norm
    ny /= norm
    nz /= norm
    return nx, ny, nz

# -------------------------
# Setup simulation
# -------------------------
h0 = generate_h0(Kx, Ky, wind_dir, wind_speed, A, g, small_wave_damping, seed=seed)

# Prepare figure and axes
fig = plt.figure(figsize=(12, 6))
ax3d = fig.add_subplot(1, 2, 1, projection='3d')
ax_map = fig.add_subplot(1, 2, 2)

# Plot limits and initial data
# If N is large, downsample for plotting to keep interactive speeds reasonable
plot_stride = 1
if N > PLOT_MAX:
    # compute integer factor to downsample so plotted resolution is <= PLOT_MAX
    factor = int(np.ceil(N / PLOT_MAX))
    xs = X[::factor, ::factor]
    ys = Y[::factor, ::factor]
    plot_stride = 1
else:
    xs = X
    ys = Y

# Empty initial surface; will be replaced per frame
surf = None
im = None

# Color mapping helper
cmap = plt.get_cmap('viridis')

# Lighting parameters for simple Lambert + specular
light_dir = np.array([0.2, 0.6, 0.7])
light_dir = light_dir / np.linalg.norm(light_dir)
specular_power = 30.0
specular_strength = 0.3

# -------------------------
# Frame update function
# -------------------------
def update_frame(frame_idx):
    global surf, im
    t = (frame_idx / FPS) * TIME_SCALE

    # compute h(k,t)
    h_k_t = h_of_k_t(h0, Kx, Ky, t)

    # convert to spatial heights
    H = heightfield_from_hk(h_k_t)
    Z = H * height_scale

    # compute normals for lighting
    nx, ny, nz = compute_normals(Z, dx)

    # compute simple Lambertian + specular intensity
    lambert = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
    # approximate view direction as (0, -1, 1) normalized for specular
    view = np.array([0.0, -0.5, 1.0])
    view = view / np.linalg.norm(view)
    # half-vector for Blinn-Phong
    half = (light_dir + view)
    half = half / (np.linalg.norm(half) + 1e-12)
    spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0.0, 1.0) ** specular_power
    intensity = lambert + specular_strength * spec
    # clip for color map
    intensity = np.clip(intensity, 0.0, 1.0)

    # prepare plot arrays (downsample if necessary)
    if N > PLOT_MAX:
        factor = int(np.ceil(N / PLOT_MAX))
        plot_X = X[::factor, ::factor]
        plot_Y = Y[::factor, ::factor]
        plot_Z = Z[::factor, ::factor]
        plot_int = intensity[::factor, ::factor]
    else:
        plot_X = X
        plot_Y = Y
        plot_Z = Z
        plot_int = intensity

    # Clear and redraw 3D surface
    ax3d.clear()
    ax3d.set_title(f"Ocean surface (t = {t:.2f} s)")
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("height (m)")
    # surface shading using facecolors from intensity and colormap
    facecolors = cmap(plot_int)
    # To avoid heavy plotting costs, use rstride/cstride parameters (they act on array indices)
    rstride = 1
    cstride = 1
    # plot surface
    surf = ax3d.plot_surface(plot_X, plot_Y, plot_Z,
                             rstride=rstride, cstride=cstride,
                             facecolors=facecolors, linewidth=0, antialiased=True, shade=False)
    # set view and limits
    ax3d.set_xlim(-L/2, L/2)
    ax3d.set_ylim(-L/2, L/2)
    # auto scale z-limits based on data
    zmax = np.nanmax(plot_Z)
    zmin = np.nanmin(plot_Z)
    # give some padding
    pad = max(0.01, 0.1 * (zmax - zmin + 1e-12))
    ax3d.set_zlim(zmin - pad, zmax + pad)
    ax3d.view_init(elev=35, azim=120)

    # Top-down height map
    ax_map.clear()
    ax_map.set_title("Top-down height map")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    im = ax_map.imshow(Z, origin='lower', extent=[-L/2, L/2, -L/2, L/2])
    # add colorbar on first frame only
    if frame_idx == 0:
        plt.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04, label='height (m)')

    return surf, im

# -------------------------
# Run animation
# -------------------------
anim = animation.FuncAnimation(fig, update_frame, frames=NUM_FRAMES, interval=1000 / FPS, blit=False)

# To display in interactive backends (e.g., running locally) use plt.show()
# To save to mp4 uncomment the writer and save lines below.
# Saving requires ffmpeg to be installed.
#
# Example:
#    Writer = animation.writers['ffmpeg']
#    writer = Writer(fps=FPS, metadata=dict(artist='ChatGPT'), bitrate=1800)
#    anim.save('phillips_ocean.mp4', writer=writer)

if __name__ == "__main__":
    # If you want to save the animation by default, uncomment below:
    # try:
    #     Writer = animation.writers['ffmpeg']
    #     writer = Writer(fps=FPS, metadata=dict(artist='ChatGPT'), bitrate=1800)
    #     anim.save('phillips_ocean.mp4', writer=writer)
    #     print("Saved phillips_ocean.mp4")
    # except Exception as e:
    #     print("Could not save MP4 (ffmpeg likely missing). Running interactive display instead.")
    plt.tight_layout()
    plt.show()
