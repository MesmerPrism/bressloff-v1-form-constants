"""Independent Bolelli and MacKay checks. Private panel audit is optional."""
import argparse
import cmath
import json
from pathlib import Path
import numpy as np
from scipy.fft import rfft2, irfft2, rfftfreq, fftfreq
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "private/papers/bolelli-prandi-2025-time-periodic-external-inputs.pdf"


def pole(lam, a):
    """Exp(-a²z²) = v. The two nearest logs bracket the principal sheet."""
    if a <= 0 or lam <= 0:
        raise ValueError("positive scales required")
    roots = np.roots([1, 0, 0, -1, 1 + 1j*lam])
    candidates = [cmath.sqrt(-cmath.log(v) - 2j*np.pi*k)/a
                  for v in roots for k in (-1, 0, 1)]
    z = min(candidates, key=lambda x: abs(x.imag))
    return complex(z.real, abs(z.imag))


def observations(lam, a):
    z = pole(lam, a)
    return np.array([z.real, z.imag, .5/z.real])


def figure5():
    data = json.loads((ROOT/"reports/bolelli-time-periodic-input.json").read_bytes())
    curves = data["figure5_source_curves"]["parameter_curves"]
    result = []
    for c in curves:
        a = c["sigma_exc"]*np.sqrt(2)*np.pi
        errors = []
        for p in c["points"]:
            expected = [p["pole_real"], p["pole_imaginary"], p["target_width_principal_pole"]]
            errors.append(abs(observations(p["frequency_lambda"], a)-expected))
        result.append(dict(a=a, max_absolute_error=np.max(errors),
                           sample_count=len(errors), predicted_at_100=observations(100, a).tolist()))
    return result


def panel_audit(path=PAPER):
    """Return aggregate diagnostics only. Fixed axes for the 2032 × 506 published panel."""
    import fitz
    with fitz.open(path) as doc:
        page = doc[12]
        pix = fitz.Pixmap(doc, page.get_images()[0][0])
        if (pix.width, pix.height, pix.n) != (2032, 506, 3):
            raise ValueError("Panel version or resolution mismatch")
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(506, 2032, 3).astype(float)
    r, g, b = rgb.transpose(2, 0, 1)
    masks = [(b-r>54) & (b>g), (r-b>100) & (r-g>32), (g-b>71) & (g-r>14)]
    # Tick positions in panel pixels. Use the outer line edge away from the
    # dashed approximation when compression merges the two lines.
    axes = [(42.5, 5.68, 420, 153.5), (725.5, 5.74, 392, 61.8), (1438.5, 5.46, 418, 121.6)]
    rows = []
    for mask, a in zip(masks, (.2, 1., .4)):
        for j, (left, dx, zero, dy) in enumerate(axes):
            factors, err, alt = [], [], []
            for lam in range(20, 96, 5):
                x = round(left+dx*lam)
                y = np.flatnonzero(mask[180 if j == 0 else 0:399, x])
                if not len(y):
                    continue
                center = y[-1]+180-1 if j == 0 else y[0]+1
                val = (zero-center)/dy
                pred = observations(lam, a)[j]
                factors.append(a*(val/pred if j == 2 else pred/val))
                err.append(abs(val-pred)*dy)
                alt.append(abs(val-observations(lam, .3)[j])*dy)
            if len(err) < 12:
                raise ValueError("Too few independent panel samples")
            rows.append(dict(a=a, quantity=["real", "imaginary", "width"][j],
                             samples=len(err), implied_a_median=np.median(factors),
                             median_error_px=np.median(err),
                             alternate_error_px=np.median(alt) if a == .4 else None))
    return rows


def front(a, lam, n=16384):
    """Linear half-space forcing. Compare the first two spatial zeros and phase."""
    dx = 40*a/n
    x = (np.arange(n)+.5)*dx-20*a
    gain = split_gain(fftfreq(n, dx)**2, a*a, 4)
    phasor = np.fft.ifft(np.fft.fft((x < 0).astype(float))/(1+1j*lam-gain))
    # Freeze the temporal phase at zero. Restrict to one side of the discontinuity.
    r = phasor.real
    idx = np.flatnonzero((x[:-1]>0) & (x[:-1]<5*a) & (r[1:]*r[:-1]<0)
                         & (abs(r[:-1])+abs(r[1:])>1e-14))
    zeros = x[idx]+dx*r[idx]/(r[idx]-r[idx+1])
    band = (x > a) & (x < 2*a)
    slope = np.polyfit(x[band], np.unwrap(np.angle(phasor[band])), 1)[0]
    return dict(a=a, frequency_lambda=lam, resolved_zeros=len(zeros),
                first_spacing=float(zeros[1]-zeros[0]) if len(zeros)>1 else None,
                log_radius_velocity=-lam/slope if lam and abs(slope)>1e-8 else None,
                min_band_amplitude=np.min(abs(phasor[band])))


def split_gain(q2, a, ratio2=2):
    return np.exp(-a*q2)-np.exp(-ratio2*a*q2)


def operator(nx, ny, dx, dy, a, ratio2, finite):
    shape = (nx*(2 if finite else 1), ny)
    gain = split_gain(fftfreq(shape[0], dx)[:, None]**2 + rfftfreq(ny, dy)**2, a, ratio2)

    def apply(u):
        return irfft2(rfft2(u, s=shape)*gain, s=shape)[:nx]
    return apply


def mackay(kind, law, dx, localized, finite):
    # Rotate target so that the carrier always runs along the short axis.
    nx, ny = round(20/dx), round(.4/dx)
    x = (np.arange(nx)+.5)*dx-10
    y = (np.arange(ny)+.5)*dx
    region = x < 2 if kind == "rays" else (abs(x) > 9.75) | (abs(x) < .25)
    drive = np.cos(5*np.pi*y)[None, :]+.025*localized*region[:, None]
    conv = operator(nx, ny, dx, dx, 1., 2, finite)
    u = drive
    for step in range(100):
        v = drive+conv(u if law == "linear" else u/(1+abs(u)))
        residual = np.max(abs(v-u))
        u = v
        if residual < 1e-11:
            break
    # Track one descending zero per carrier period by subpixel interpolation.
    i, j = np.nonzero((u[:, :-1] >= 0) & (u[:, 1:] < 0))
    if not np.array_equal(i, np.arange(nx)):
        raise ValueError("Grating topology changed")
    shift = y[j]+dx*u[i, j]/(u[i, j]-u[i, j+1])-.1
    return dict(kind=kind, law=law, dx=dx, localized=localized,
                boundary="zero" if finite else "periodic", residual=residual,
                iterations=step+1, zero_shift_max=np.max(abs(shift)),
                zero_shift_outside=np.max(abs(shift[~region])),
                zero_shift_profile=np.round(shift.reshape(100, -1).mean(1), 8).tolist())


def periodic_field(law, nx, ny, steps, warm=False):
    """Eq. 91. Integrate the uniform oscillatory drive exactly by subtraction."""
    x = (np.arange(nx)+.5)*20/nx-10
    y = np.arange(ny)/ny
    static = (x[:, None]<5)*np.cos(2*np.pi*y)
    lam = 60.
    dt = 2*np.pi/(lam*steps)
    gain = operator(nx, ny, 20/nx, 1/ny, .16, 4, False)
    transfer = {"linear": lambda s: s, "caption": lambda s: np.clip(s, -1.5, 3),
                "remark": lambda s: np.clip(3*s, -1.5, 1)}[law]
    phase = np.arange(2*steps)*np.pi/steps
    wave = (np.cos(phase)+lam*np.sin(phase))/(1+lam**2)
    additive = wave[:, None, None]*(x[:, None]>=5)
    u = static.copy()
    if warm:
        # Distinct initial condition from the cycle-averaged equation.
        # Final closure always uses the fully time-resolved integrator.
        for _ in range(2500):
            rates = transfer(u+additive[::2]).mean(0)
            delta = static-u+gain(rates)
            u += .5*delta
            if np.max(abs(delta)) < 1e-10:
                break
    for cycle in range(1, 3001 if warm else 601):
        start = u.copy()
        frames = []
        for k in range(0, 2*steps, 2):
            frames.append(u+additive[k])
            mid = u+dt*.5*(static-u+gain(transfer(frames[-1])))
            u += dt*(static-mid+gain(transfer(mid+additive[k+1])))
        closure = np.max(abs(u-start))
        if closure < 1e-8:
            break
    frames = np.asarray(frames)
    amp = 2*abs(np.fft.rfft(frames.mean(2), axis=0)[1])/steps
    # Map an annular band in log-radius coordinates, with angular wrap.
    v, w = np.mgrid[-1:1:128j, -1:1:128j]
    radius = np.hypot(v, w)
    coords = [(15+np.log(np.maximum(radius, .05)/.4))*nx/20-.5,
              np.arctan2(v, w)*ny/(2*np.pi)]
    retinal = np.stack([map_coordinates(f, coords, order=1, mode="grid-wrap")
                        for f in frames[::4]])
    band = (radius >= .05) & (radius <= 1)
    return dict(law=law, nx=nx, ny=ny, steps=steps, closure=closure, periods=cycle,
                initialization="cycle_average" if warm else "static",
                converged=bool(closure<1e-8), far_field_amplitude=amp[np.argmin(abs(x-7.5))],
                far_field_amplitude_error=abs(amp[np.argmin(abs(x-7.5))]-1/np.hypot(1, lam)),
                retinal_switch_fraction=np.mean(np.ptp(np.sign(retinal[:, band]), axis=0)>0),
                cortical_switch_fraction=np.mean(np.ptp(np.sign(frames), axis=0)>0),
                static_side_leakage=amp[(x>4.5)&(x<5)].mean(),
                profile=np.round(amp[(x>4)&(x<6)], 9).tolist())


def metadata(family, key):
    return dict(model_family=family, source_key=key, implementation_status="independent_numerical_probe",
                public_claim_level="diagnostic", rights_status="generated_metrics_only")


def report():
    return dict(format="localized-checks-v1", **metadata("driven_neural_fields", "localized_checks"),
                bolelli=dict(**metadata("bolelli_time_periodic_input", "bolelli_prandi_2025"),
                             figure5=figure5(), figure6=[front(a, lam) for a in [.2, 1., .4]
                                                        for lam in [0, 100]],
                             figure8=[periodic_field(law, n, ny, steps, warm)
                             for n, ny, steps in [(320, 16, 12), (640, 32, 24)]
                             for law, warm in [("linear", False), ("caption", False),
                                               ("remark", False), ("remark", True)]]),
                mackay=dict(**metadata("mackay_localized_input", "tamekue_prandi_chitour_2024"),
                            controls=[mackay(k, law, dx, perturb, finite)
                            for dx in [.02, .01] for k in ["rays", "target"]
                            for law in ["linear", "saturating"] for perturb in [False, True]
                            for finite in [False, True]]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--audit", action="store_true", help="Panel metrics on stdout, requires private paper")
    args = cli.parse_args()
    if args.audit:
        print(json.dumps(panel_audit(), indent=2))
    if args.out or not args.audit:
        data = json.dumps(report(), indent=2, allow_nan=False)+"\n"
        if args.out:
            args.out.write_text(data, encoding="utf-8", newline="\n")
        else:
            print(data, end="")
