"""
TP particle filter for mobile robots localization

authors: Goran Frehse, David Filliat, Nicolas Merlinge
(Modified with stability fixes and full PF implementation)
"""

from math import sin, cos, atan2, pi
import matplotlib.pyplot as plt
import numpy as np
seed = 123456
np.random.seed(seed)

import os
try:
    os.makedirs("outputs")
except:
    pass

# ---- Simulator class (world, control and sensors) ----

class Simulation:
    def __init__(self, Tf, dt_pred, xTrue, QTrue, xOdom, Map, RTrue, dt_meas):
        self.Tf = Tf
        self.dt_pred = dt_pred
        self.nSteps = int(np.round(Tf/dt_pred))
        self.QTrue = QTrue
        self.xTrue = xTrue
        self.xOdom = xOdom
        self.Map = Map
        self.RTrue = RTrue
        self.dt_meas = dt_meas
        
    # return true control at step k
    def get_robot_control(self, k):
        # generate sin trajectory
        u = np.array([[0, 0.025,  0.1*np.pi / 180 * sin(3*np.pi * k / self.nSteps)]]).T
        return u
    
    
    # simulate new true robot position
    def simulate_world(self, k):
        dt_pred = self.dt_pred
        u = self.get_robot_control(k)
        self.xTrue = tcomp(self.xTrue, u, dt_pred)
        self.xTrue[2, 0] = angle_wrap(self.xTrue[2, 0])
    
    
    # compute and return noisy odometry
    def get_odometry(self, k):
        # Ensuring random repeatability for a given k
        np.random.seed(seed*2 + k)
        
        # Model
        dt_pred = self.dt_pred
        u = self.get_robot_control(k)
        xnow = tcomp(self.xOdom, u, dt_pred)
        uNoise = np.sqrt(self.QTrue) @ np.random.randn(3)
        uNoise = np.array([uNoise]).T
        xnow = tcomp(xnow, uNoise, dt_pred)
        self.xOdom = xnow
        u_tilda = u + dt_pred*uNoise
        return xnow, u_tilda


    # generate a noisy observation of a random landmark
    def get_observation(self, k):
        # Ensuring random repeatability for a given k
        np.random.seed(seed*3 + k)

        # Model
        if k*self.dt_pred % self.dt_meas == 0:
            # if k*self.dt_pred >=250 and k*self.dt_pred < 350:
            #     notValidCondition = True # False: measurement valid / True: measurement invalid
            # else:
            #     notValidCondition = False
            notValidCondition = False
            if notValidCondition:
                z = None
                iFeature = None
            else:
                iFeature = np.random.randint(0, self.Map.shape[1] - 1)
                zNoise = np.sqrt(self.RTrue) @ np.random.randn(2)
                zNoise = np.array([zNoise]).T
                z = observation_model(self.xTrue, iFeature, self.Map) + zNoise
                z[1, 0] = angle_wrap(z[1, 0])
        else:
            z = None
            iFeature = None
        return [z, iFeature]



# ---- Particle Filter: model functions ----

# evolution model (f)
def motion_model(x, u_tilda, dt_pred, QEst):
    """
    x: current particle state (3x1) [x, y, heading]
    u_tilda: measured/noisy control input (3x1) [Vx, Vy, omega]
    dt_pred: prediction time step
    QEst: process noise covariance used by the filter (diagonal here)
    
    We sample zero-mean Gaussian process noise in control space
    and integrate using the same kinematics as the simulator (tcomp).
    NOTE: u_tilda already contains odometry noise; keep QEst modest.
    """
    wk = (np.sqrt(QEst) @ np.random.randn(3)).reshape(3, 1)  # process noise sample
    u_eff = u_tilda + wk                                      # effective control
    xPred = tcomp(x, u_eff, dt_pred)                          # integrate one step
    xPred[2, 0] = angle_wrap(xPred[2, 0])                     # keep angle in [-pi, pi]
    return xPred


# observation model (h)
def observation_model(xVeh, iFeature, Map):
    """
    xVeh: vehicle state (3x1)
    iFeature: observed landmark index
    Map: 2 x nLandmarks with landmark positions

    Measurement = [range; bearing], with bearing relative to vehicle heading.
    """
    dx = Map[0, iFeature] - xVeh[0, 0]
    dy = Map[1, iFeature] - xVeh[1, 0]
    r = np.sqrt(dx**2 + dy**2)
    phi = atan2(dy, dx) - xVeh[2, 0]
    phi = angle_wrap(phi)
    z = np.array([[r], [phi]])
    return z


# ---- particle filter implementation ----

# Particle filter resampling
def re_sampling(px, pw, nParticles):
    """
    Low-variance resampling (a.k.a. systematic resampling).

    px: particles array (3 x N)
    pw: weights (N,)
    returns: (resampled particles, reset uniform weights)
    """

    w_cum = np.cumsum(pw)
    base = np.arange(0.0, 1.0, 1 / nParticles)
    re_sample_id = base + np.random.uniform(0, 1 / nParticles)
    indexes = []
    ind = 0
    for ip in range(nParticles):
        while re_sample_id[ip] > w_cum[ind]:
            ind += 1
        indexes.append(ind)

    px = px[:, indexes]
    # normalization: after resampling, set uniform weights
    pw = np.ones(pw.shape)
    pw = pw / np.sum(pw)

    return px, pw


# ---- Utility functions ----

# Init displays
show_animation = True
f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(14, 7))
ax3 = plt.subplot(3, 2, 2)
ax4 = plt.subplot(3, 2, 4)
ax5 = plt.subplot(3, 2, 6)


# fit angle between -pi and pi
def angle_wrap(a):
    if (a > np.pi):
        a = a - 2 * pi
    elif (a < -np.pi):
        a = a + 2 * pi
    return a


# compose two transformations
def tcomp(tab, tbc, dt):
    assert tab.ndim == 2 # e.g., robot state [x, y, heading]
    assert tbc.ndim == 2 # e.g., robot control [Vx, Vy, angular rate]
    # dt : time-step (s)

    angle = tab[2, 0] + dt * tbc[2, 0] # angular integration by Euler

    angle = angle_wrap(angle)
    s = sin(tab[2, 0])
    c = cos(tab[2, 0])
    position = tab[0:2] + dt * np.array([[c, -s], [s, c]]) @ tbc[0:2] # position integration by Euler
    out = np.vstack((position, angle))

    return out


def plotParticles(simulation, k, iFeature, hxTrue, hxOdom, hxEst, hxError, hxSTD, htime, nParticles, xParticles, xEst, wp, save = True):
    # simulation : Simulation object (containing world simulation and sensors)
    # k : current time-step
    # iFeature : index of the current emitting landmark
    # hxTrue : true trajectory
    # hxOdom : odometric trajectory
    # hxEst : estimated trajectory
    # hxError : error (basically "hxEst - hxTrue")
    # hxSTD : standard deviation on estimate
    # save : True to save figure as image
        
    # for stopping simulation with the ESC key.
    times = np.stack(htime)
    plt.gcf().canvas.mpl_connect('key_release_event',
                lambda event: [exit(0) if event.key == 'escape' else None])

    ax1.cla()

    # Plot true landmarks and trajectory
    ax1.plot(simulation.Map[0, :], simulation.Map[1, :], "*k")
    ax1.plot(hxTrue[0, :], hxTrue[1, :], "-k", label="True")
    if iFeature != None: ax1.plot([simulation.xTrue[0][0], simulation.Map[0, iFeature]], [simulation.xTrue[1][0], simulation.Map[1, iFeature]], "-b")

    # Plot odometry trajectory
    ax1.plot(hxOdom[0, :], hxOdom[1, :], "-g", label="Odom")

    # Plot estimated trajectory and current particles
    ax1.plot(hxEst[0, :], hxEst[1, :], "-r", label="Part. Filt.")
    ax1.plot(xEst[0], xEst[1], ".r")
    ax1.scatter(xParticles[0, :], xParticles[1, :], s=wp*10)
    for i in range(nParticles):
        ax1.arrow(xParticles[0, i], xParticles[1, i], 5*np.cos(xParticles[2, i]+np.pi/2), 5*np.sin(xParticles[2, i]+np.pi/2), color = 'orange')

    ax1.axis([-60, 60, -60, 60])
    ax1.grid(True)
    ax1.legend()

    # plot error curves
    ax3.plot(times, hxError[0, :], 'b')
    ax3.plot(times,  3.0 * hxSTD[0, :], 'r')
    ax3.plot(times, - 3.0 * hxSTD[0, :], 'r')
    ax3.grid(True)
    ax3.set_ylabel('x (m)')
    ax3.set_xlabel('time (s)')
    ax3.set_title(r"Real error (blue) and 3 $\sigma$ covariances (red)")

    ax4.plot(times, hxError[1, :], 'b')
    ax4.plot(times, 3.0 * hxSTD[1, :], 'r')
    ax4.plot(times, -3.0 * hxSTD[1, :], 'r')
    ax4.grid(True)
    ax4.set_ylabel('y (m)')
    ax5.set_xlabel('time (s)')

    ax5.plot(times, hxError[2, :], 'b')
    ax5.plot(times, 3.0 * hxSTD[2, :], 'r')
    ax5.plot(times, -3.0 * hxSTD[2, :], 'r')
    ax5.grid(True)
    ax5.set_ylabel(r"$\theta$ (rad)")
    ax5.set_xlabel('time (s)')

    if save: plt.savefig(r'outputs/SRL' + str(k) + '.png')
#        plt.pause(0.01)


import numpy as np

def resample_residual_systematic(px, pw, n_particles, roughen_cov=None, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    Nw   = n_particles * pw
    nums = np.floor(Nw).astype(int)            # how many copies deterministically
    R    = int(n_particles - np.sum(nums))     # number of residual draws to complete N

    base_idx = np.repeat(np.arange(pw.size), nums)

    residual = Nw - nums                       # in [0, 1)
    sum_res  = residual.sum()

    if R > 0 and sum_res > 0:
        # Normalize residuals to form a pmf
        q = residual / sum_res
        cdf = np.cumsum(q)

        # Systematic grid on (0, 1]
        u0 = rng.uniform(0.0, 1.0 / R)
        u  = u0 + (np.arange(R) / R)

        # For each u, find first cdf >= u
        add_idx = np.searchsorted(cdf, u, side='left')
        idx = np.concatenate([base_idx, add_idx])
    else:
        if base_idx.size == 0:
            idx = np.zeros(n_particles, dtype=int)
        else:
            pad = np.full(n_particles - base_idx.size, base_idx[-1], dtype=int)
            idx = np.concatenate([base_idx, pad])

    px_new = px[:, idx]

    if roughen_cov is not None:
        noise = rng.multivariate_normal(
            mean=np.zeros(px.shape[0]),
            cov=roughen_cov,
            size=px_new.shape[1]
        ).T
        px_new = px_new + noise
        if px_new.shape[0] >= 3:
            px_new[-1, :] = ((px_new[-1, :] + np.pi) % (2*np.pi)) - np.pi

    pw_new = np.full(pw.shape, 1.0 / n_particles)

    return px_new, pw_new


# =============================================================================
# Main Program
# =============================================================================

def main(theta_eff=0.3, is_plot=True,         # scene plots
         nParticles=300, Tf=1000, dt_pred=1, dt_meas=1,
         nLandmarks=5, QTrue=None, RTrue=None,
         QEst=None, REst=None,
         snapshot_every=50):                   # periodically save weights for Q5
    """
    Executes the Particle Filter and returns:
      - final_weights   : weights at the end of the simulation
      - weight_snapshots: list of weight vectors (at regular intervals)
      - neff_trace      : time series of Neff
      - resampling_count: number of resamplings performed
    """

    # ---------- Default parameters ----------
    if QTrue is None:
        QTrue = (np.diag([0.02, 0.02, 1*pi/180]) ** 2)
    if RTrue is None:
        RTrue = (np.diag([0.5, 1*pi/180]) ** 2)
    if QEst is None:
        QEst = 1 * np.eye(3, 3) @ QTrue
    if REst is None:
        REst = 2 * np.eye(2, 2) @ RTrue

    # ---------- Map and initial states ----------
    Map = 120*np.random.rand(2, nLandmarks)-60
    xTrue = np.array([[1, -50, 0]]).T
    xOdom = xTrue.copy()

    # ---------- Particles ----------
    xParticles = xTrue + np.diag([1, 1, 0.1]) @ np.random.randn(3, nParticles)
    wp = np.ones((nParticles,)) / nParticles

    # ---------- Initial estimate ----------
    xEst = np.average(xParticles, axis=1, weights=wp).reshape(3, 1)
    xSTD = np.sqrt(np.average((xParticles-xEst)*(xParticles-xEst), axis=1, weights=wp)).reshape(3, 1)

    # ---------- History for trajectory plots (optional) ----------
    hxEst, hxTrue, hxOdom = xEst, xTrue, xOdom
    err = xEst - xTrue
    err[2, 0] = angle_wrap(err[2, 0])
    hxError, hxSTD = err, xSTD
    htime = [0]

    # ---------- Simulator ----------
    simulation = Simulation(Tf, dt_pred, xTrue, QTrue, xOdom, Map, RTrue, dt_meas)
    if is_plot:
        plotParticles(simulation, 0, None, hxTrue, hxOdom, hxEst, hxError, hxSTD, htime, nParticles, xParticles, xEst, wp, save=True)

    REst_inv = np.linalg.inv(REst)

    # ---------- Metrics for Q5 ----------
    resampling_count = 0
    neff_trace = []
    weight_snapshots = []

    # ---------- Temporal loop ----------
    for k in range(1, simulation.nSteps):
        htime.append(k*simulation.dt_pred)

        simulation.simulate_world(k)
        xOdom, u_tilda = simulation.get_odometry(k)

        # Prediction
        for p in range(nParticles):
            xParticles[:, p:p+1] = motion_model(xParticles[:, p:p+1], u_tilda, simulation.dt_pred, QEst)

        # Correction
        z, iFeature = simulation.get_observation(k)
        if z is not None:
            logw = np.log(wp + 1e-300)
            for p in range(nParticles):
                zPred = observation_model(xParticles[:, p:p+1], iFeature, simulation.Map)
                Innov = z - zPred
                Innov[1, 0] = angle_wrap(Innov[1, 0])
                quad = (Innov.T @ REst_inv @ Innov).item()
                logw[p] += -0.5 * quad
            logw -= np.max(logw)
            wp = np.exp(logw)

        # Normalization and metrics
        wp = wp / (np.sum(wp) + 1e-300)
        Neff = 1.0 / np.sum(wp**2)
        neff_trace.append(Neff)

        # if Neff < nParticles * theta_eff:
        #     # pre-resampling snapshot
        #     # weight_snapshots.append(wp.copy())
        #     xParticles, wp = re_sampling(xParticles, wp, nParticles)
        #     resampling_count += 1

        if Neff < nParticles * theta_eff:
            roughen = np.diag([0.02, 0.02, (0.5*np.pi/180)**2])  # tiny jitter; tune if needed
            xParticles, wp = resample_residual_systematic(
                xParticles, wp, n_particles=nParticles, roughen_cov=roughen
            )

        # (also keep periodic snapshots, if desired)
        if snapshot_every and (k % snapshot_every == 0):
            weight_snapshots.append(wp.copy())

        # Estimation + histories (for optional plot)
        xEst = np.average(xParticles, axis=1, weights=wp).reshape(3, 1)
        PEst = np.zeros((3, 3))
        for p in range(nParticles):
            dxp = xParticles[:, p:p+1] - xEst
            dxp[2, 0] = angle_wrap(dxp[2, 0])
            PEst += wp[p] * (dxp @ dxp.T)
        xSTD = np.sqrt(np.diag(PEst)).reshape(3, 1)

        hxTrue = np.hstack((hxTrue, simulation.xTrue))
        hxOdom = np.hstack((hxOdom, simulation.xOdom))
        hxEst = np.hstack((hxEst, xEst))
        err = xEst - simulation.xTrue
        err[2, 0] = angle_wrap(err[2, 0])
        hxError = np.hstack((hxError, err))
        hxSTD = np.hstack((hxSTD, xSTD))

        if is_plot and k*simulation.dt_pred % 20 == 0:
            plotParticles(simulation, k, iFeature, hxTrue, hxOdom, hxEst, hxError, hxSTD, htime, nParticles, xParticles, xEst, wp, save=True)

    # (optional) final error metrics
    tErrors = np.sqrt(np.square(hxError[0, :]) + np.square(hxError[1, :]))
    print("Mean (var) translation error : {:e} ({:e})".format(np.mean(tErrors), np.var(tErrors)))

    # Main result for Q5
    return {
        "final_weights": wp.copy(),
        "weight_snapshots": weight_snapshots,
        "neff_trace": neff_trace,
        "resampling_count": resampling_count,
        "nParticles": nParticles
    }


# =============================================================================
# Q5 — Generation of weight histograms vs theta_eff
# =============================================================================

# theta_list = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
# results = []

# for th in theta_list:
#     print(f"[Q5] Running with theta_eff={th:.1f}")
#     res = main(theta_eff=th, is_plot=True, snapshot_every=60)  # without trajectory plots
#     results.append(res)

# # If you still just want "hist_wp", you can extract it like this:
# hist_wp = []
# for res in results:
#     # use a recent snapshot (before the last resampling) if it exists; otherwise use final weights
#     w = res["weight_snapshots"][-1] if res["weight_snapshots"] else res["final_weights"]
#     hist_wp.append(w)

# # ---- Plot histograms (one per theta_eff) ----
# ncols = 3
# nrows = int(np.ceil(len(theta_list) / ncols))
# fig, axes = plt.subplots(nrows, ncols, figsize=(14, 8))
# axes = np.array(axes).reshape(nrows, ncols)

# for i, th in enumerate(theta_list):
#     r, c = divmod(i, ncols)
#     ax = axes[r, c]
#     w = hist_wp[i]
#     bins = np.linspace(0.0, max(1e-6, w.max()), 25)
#     ax.hist(w, bins=bins)
#     ax.set_xlim(0.0, bins[-1])
#     ax.set_title(f"theta_eff={th:.1f}")
#     ax.set_xlabel("weight value")
#     ax.set_ylabel("frequency")
#     ax.grid(True)

# # Hide extra axes
# for j in range(len(theta_list), nrows * ncols):
#     r, c = divmod(j, ncols)
#     axes[r, c].axis("off")

# fig.suptitle("Q5: Histograms of particle weights for different theta_eff")
# fig.tight_layout(rect=[0, 0, 1, 0.96])
# fig.savefig("outputs/q5_hist_wp_by_theta.png")
# plt.show()

# # ---- (Optional) Summary: average Neff/N and number of resamplings per theta_eff ----
# fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
# xs = theta_list
# neff_norm = [np.mean(res["neff_trace"]) / res["nParticles"] for res in results]
# res_cnt = [res["resampling_count"] for res in results]

# ax2[0].plot(xs, neff_norm, marker="o")
# ax2[0].set_title("Average Neff/N vs theta_eff")
# ax2[0].set_xlabel("theta_eff")
# ax2[0].set_ylabel("Neff / N")
# ax2[0].grid(True)

# ax2[1].bar([str(x) for x in xs], res_cnt)
# ax2[1].set_title("Number of resamplings vs theta_eff")
# ax2[1].set_xlabel("theta_eff")
# ax2[1].set_ylabel("Resampling count")
# ax2[1].grid(True)

# fig2.tight_layout()
# fig2.savefig("outputs/q5_neff_resampling_summary.png")


main(theta_eff=0.3, is_plot=True, nParticles=300, Tf=1800, dt_pred=1, dt_meas=1,
         nLandmarks=50, snapshot_every=60)

plt.show()
