import os, sys, timeit, warnings
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator
from pyqsofit.PyQSOFit import QSOFit

warnings.filterwarnings("ignore")

path_ex  = '/work/11161/kanyuni/ls6/quassiQ_project/desi-dr1-quasar-vac'  # qsopar.fits, fe_uv.txt, fe_optical.txt
path_out = '/work/11161/kanyuni/ls6/quassiQ_project/fitting'
out_dir  = os.path.join(path_out, 'test')
RESULTS_CSV = os.path.join(out_dir, 'bh_properties_all_targets.csv')
path_fit = os.path.join(out_dir, 'params')   # patched copy of the VAC parameter files used for fitting
VAC_CATALOG = '/work/11161/kanyuni/ls6/quassiQ_project/desi-dr1-quasar-vac/download/desi_dr1_Sep26_z_final.fits'  # unzipped; needs Z_SYS, LOGLBOL, LOGMBH, SNR_ALL_MEDIAN

OUT   = Path('/work/10579/prisha/ls6/desi_project/output_coadds')
RECON = Path('/work/10579/prisha/ls6/desi_project/reconstructions')
CATALOG = "/work/10579/prisha/ls6/desi_project/final_subset.csv"

TARGETS = {
    39633100518459964: dict(
        bright=OUT/'39633100518459964'/'coadd-5-1766-20210519-39633100518459964.fits',
        dim   =OUT/'39633100518459964'/'coadd-9-11150-20220529-39633100518459964.fits',
        recon_dates=dict(bright='20210519', dim='20220529')),
    39628216956095947: dict(
        bright=OUT/'39628216956095947'/'coadd-7-10628-20220531-39628216956095947.fits',
        dim   =OUT/'39628216956095947'/'coadd-9-1421-20210608-39628216956095947.fits',
        recon_dates=dict(bright='20220531', dim='20210608')),
    39628502256844881: dict(
        bright=OUT/'39628502256844881'/'coadd-9-8828-20220409-39628502256844881.fits',
        dim   =OUT/'39628502256844881'/'coadd-9-80895-20210403-39628502256844881.fits',
        recon_dates=dict(bright='20220409', dim='20210403')),
}

# Z_FIT per target. Overrides win; otherwise looked up in CATALOG.
Z_OVERRIDE = {39633100518459964: 2.23509931}

def get_z(tid, catalog=None):
    if tid in Z_OVERRIDE:
        return Z_OVERRIDE[tid]
    zs = catalog.loc[catalog["TARGETID"] == tid, "Z"]
    if zs.empty:
        raise KeyError(f"{tid} not in {CATALOG}; add it to Z_OVERRIDE")
    return float(zs.iloc[0])


def prepare_params():
    """Copy the VAC qsopar.fits and Fe templates into path_fit, rebuilding MEASURE_INFO in the column
    format the installed PyQSOFit reads (cont_loc, Fe_flux_range). Priors/windows are kept as in the VAC."""
    from astropy.io import fits
    from astropy.table import Table
    os.makedirs(path_fit, exist_ok=True)
    with fits.open(os.path.join(path_ex, 'qsopar.fits')) as h:
        for i, hdu in enumerate(h):
            names = hdu.columns.names if hasattr(hdu, 'columns') else ''
            print(f"qsopar.fits ext {i}: {hdu.name} {names}")
        measure_info = Table(
            [[[1350, 1700, 2500, 3000, 4200, 5100]],            # continuum luminosity wavelengths
             [[[2250, 2650], [4434, 4684]]]],                   # UV and optical Fe II flux windows
            names=['cont_loc', 'Fe_flux_range'], dtype=['float32', 'float32'])
        hdr4 = fits.Header()
        hdr4['cont_loc'] = 'The wavelength of continuum luminosity in results'
        hdr4['Fe_flux_range'] = 'Fe emission wavelength range calculated in results'
        out = fits.HDUList([h[0], h[1], h[2], h[3],
                            fits.BinTableHDU(data=measure_info, header=hdr4, name='measure_info')])
        out.writeto(os.path.join(path_fit, 'qsopar.fits'), overwrite=True)
    for f in ('fe_uv.txt', 'fe_optical.txt'):
        shutil.copy(os.path.join(path_ex, f), os.path.join(path_fit, f))


def load_coadd(path):
    from astropy.io import fits
    from desispec.io import read_spectra
    from desispec.coaddition import coadd_cameras
    with fits.open(path) as h:
        ra  = float(h["FIBERMAP"].data["TARGET_RA"][0])
        dec = float(h["FIBERMAP"].data["TARGET_DEC"][0])
    spec = coadd_cameras(read_spectra(str(path)))
    band = spec.bands[0]
    wave, flux, ivar = spec.wave[band], spec.flux[band][0], spec.ivar[band][0]
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    return wave[good], flux[good], 1 / np.sqrt(ivar[good]), ra, dec


def run_fit(path, z, name):
    lam, flux, err, ra, dec = load_coadd(path)
    fit = QSOFit(lam, flux, err, z, ra=ra, dec=dec, path=path_fit)
    fit.Fit(name=name, nsmooth=1, and_mask=False, or_mask=False,
            reject_badpix=True, deredden=True, wave_range=None, wave_mask=None,
            decompose_host=(z < 1.0), host_prior=(z < 1.0), host_prior_scale=0.2,
            host_line_mask=True, decomp_na_mask=True,
            qso_type='CZBIN1', npca_qso=10, host_type='PCA', npca_gal=5,
            Fe_uv_op=True, poly=True, BC=False, initial_guess=None,
            rej_abs_conti=True, n_pix_min_conti=100,
            linefit=True, rej_abs_line=True,
            MC=True, nsamp=10, MCMC=False,            # paper: 10 MC trials
            param_file_name='qsopar.fits',
            save_result=False, save_fits_path=path_out,
            plot_fig=False, save_fig=False, verbose=False,
            kwargs_plot={'save_fig_path': '.', 'broad_fwhm': 1200})
    return fit

C_KMS = 299792.458
RECIPES = {  # paper Eq. 1: logM = a + b*log(lambda L/1e44) + 2*log(FWHM/km/s)
    'HB':   dict(fwhm='Hb_whole_br_fwhm',   lum='L5100', bc=9.26, a=0.91, b=0.50),
    'MGII': dict(fwhm='MgII_whole_br_fwhm', lum='L3000', bc=5.15, a=0.74, b=0.62),
    'CIV':  dict(fwhm=None,                 lum='L1350', bc=3.81, a=0.66, b=0.53),
}


def civ_fwhm_mod(fit, frac_min=0.05):
    """FWHM of broad CIV after dropping Gaussians with <5% of the broad flux."""
    p = dict(zip(fit.gauss_result_name, fit.gauss_result))
    comps = [[float(p[f"{k[:-6]}_{s}"]) for s in ("scale", "centerwave", "sigma")]
             for k in p if k.startswith("CIV_br") and k.endswith("_scale")]
    if not comps:
        return np.nan
    flux = np.array([a * s * np.sqrt(2 * np.pi) for a, _, s in comps])
    if flux.sum() <= 0:
        return np.nan
    keep = [g for g, f in zip(comps, flux) if f / flux.sum() >= frac_min]
    mu = np.mean([g[1] for g in keep])
    lnw = np.linspace(mu - 0.05, mu + 0.05, 20001)
    prof = sum(fit.Onegauss(lnw, g) for g in keep)
    idx = np.where(prof >= prof.max() / 2)[0]
    return (lnw[idx[-1]] - lnw[idx[0]]) * C_KMS


def choose_fiducial(z_pip, ok):
    if 0.6 <= z_pip <= 2.2 and ok['MGII']: return 'MGII'
    if z_pip <= 0.8 and ok['HB']:          return 'HB'
    if z_pip >= 1.8 and ok['CIV']:         return 'CIV'
    return None


def bh_properties(fit, z_pip):
    lines = dict(zip(fit.line_result_name, fit.line_result))
    cont  = dict(zip(fit.conti_result_name, fit.conti_result))
    out, ok = {}, {}
    for key, r in RECIPES.items():
        if key == 'CIV':
            w0  = float(lines.get('CIV_whole_br_fwhm', np.nan))
            w0e = float(lines.get('CIV_whole_br_fwhm_err', np.nan))
            fw = civ_fwhm_mod(fit)
            fw_err = fw * w0e / w0 if w0 > 0 else np.nan   # fractional error carried over
        else:
            fw = float(lines.get(r['fwhm'], np.nan))
            fw_err = float(lines.get(r['fwhm'] + '_err', np.nan))
        logL = float(cont.get(r['lum'], np.nan))
        logL_err = float(cont.get(r['lum'] + '_err', np.nan))
        ok[key] = bool(np.all(np.isfinite([fw, fw_err, logL, logL_err])) and fw > 0 and logL > 0)
        out[f'FWHM_{key}'] = fw
        if ok[key]:
            out[f'logMBH_{key}'] = r['a'] + r['b'] * (logL - 44) + 2 * np.log10(fw)
            out[f'logMBH_{key}_err'] = np.hypot(2 * fw_err / (fw * np.log(10)), r['b'] * logL_err)
            out[f'logLbol_{key}'] = logL + np.log10(r['bc'])
            out[f'logLbol_{key}_err'] = logL_err
        else:
            for k in (f'logMBH_{key}', f'logMBH_{key}_err', f'logLbol_{key}', f'logLbol_{key}_err'):
                out[k] = np.nan
    fid = choose_fiducial(z_pip, ok)
    out['fiducial'] = fid
    keys = ('logMBH', 'logMBH_err', 'logLbol', 'logLbol_err', 'logLedd_ratio', 'logLedd_ratio_err')
    if fid:
        out['logMBH'], out['logMBH_err'] = out[f'logMBH_{fid}'], out[f'logMBH_{fid}_err']
        out['logLbol'], out['logLbol_err'] = out[f'logLbol_{fid}'], out[f'logLbol_{fid}_err']
        out['logLedd_ratio'] = out['logLbol'] - np.log10(1.26e38) - out['logMBH']
        out['logLedd_ratio_err'] = np.hypot(out['logLbol_err'], out['logMBH_err'])
    else:
        out.update({k: np.nan for k in keys})
    return out

EPOCH_COLORS = {'bright': 'tab:orange', 'dim': 'tab:blue'}
BROAD_LINES = {"Lyα": 1215.67, "Si IV + O IV]": 1400.0, "C IV": 1549.0,
               "C III]": 1909.0, "Mg II": 2798.75}


def plot_target(tid, epoch_fits):
    from astropy.io import fits
    info = TARGETS[tid]
    fig, (ax_total, ax_cont, ax_lines) = plt.subplots(
        3, 1, figsize=(14, 8), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [2, 1, 1]})
    for epoch, color in EPOCH_COLORS.items():
        fit = epoch_fits[(tid, epoch)]
        wave_obs = fit.wave * (1 + fit.z)
        err_obs = np.interp(wave_obs, fit.lam_in, fit.err_in)
        err_fit = np.interp(fit.wave, fit.wave_prereduced, fit.err_prereduced)
        scale = err_obs / err_fit
        continuum = fit.PL_poly_BC
        fe_ii = fit.f_conti_model - continuum
        emission = fit.f_line_model
        total = fit.f_conti_model + emission

        ax_total.plot(fit.lam_in, fit.flux_in, color=color, alpha=0.3, lw=0.7, label=f"{epoch} DESI")
        ax_total.plot(wave_obs, total * scale, color=color, lw=1.7, label=f"{epoch} PyQSOFit")
        ax_cont.plot(wave_obs, continuum * scale, color=color)
        ax_cont.plot(wave_obs, fe_ii * scale, color=color, ls="--")
        ax_lines.plot(wave_obs, emission * scale, color=color)

        date = info['recon_dates'][epoch]
        recon_path = RECON / str(tid) / date / f"recon_{tid}_{date}.fits"
        if recon_path.exists():
            with fits.open(recon_path) as hdul:
                recon = hdul[1]
                z_recon = float(recon.header["Z"])
                norm = float(recon.header["NORM"])
                rw = np.asarray(recon.data["REST_WAVE"]).ravel() * (1 + z_recon)
                rf = np.asarray(recon.data["RECON_FLUX"]).ravel() * (norm if norm > 0 else 1.0)
            ax_total.plot(rw, rf, color=color, ls="--", lw=1.6, label=f"{epoch} SpenderQ")
        else:
            print(f"no reconstruction for {tid} {epoch}: {recon_path}")

    z0 = epoch_fits[(tid, 'bright')].z
    for label, wave_rest in BROAD_LINES.items():
        center = wave_rest * (1 + z0)
        for ax, y, va in ((ax_total, 0.04, "bottom"), (ax_lines, 0.97, "top")):
            ax.axvline(center, color="0.4", ls=":", lw=0.9, alpha=0.65)
            ax.text(center, y, label, transform=ax.get_xaxis_transform(),
                    ha="center", va=va, fontsize=9, clip_on=True,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax_total.set_title(f"TARGETID {tid}  (z = {z0:.4f})")
    ax_total.legend(ncol=3, fontsize=9)
    ax_cont.set_title("Quasar continuum (solid) and Fe II (dashed)", loc="left")
    ax_lines.set_title("Emission-line model", loc="left")
    ax_lines.set_xlabel("Observed wavelength (Å)")
    fig.supylabel(r"Flux density ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)")
    fig.savefig(os.path.join(out_dir, f"{tid}_fit_spender.png"), dpi=200)
    plt.close(fig)


def line_complexes():
    """Line complexes from the VAC LINE_PRIORS: {complex: {minwav, maxwav, lines: {linename: rest wavelength}}}."""
    from astropy.io import fits
    comps = {}
    with fits.open(os.path.join(path_fit, 'qsopar.fits')) as h:
        for row in h[1].data:
            c = comps.setdefault(str(row['compname']).strip(),
                                 dict(minwav=float(row['minwav']), maxwav=float(row['maxwav']), lines={}))
            c['lines'][str(row['linename']).strip()] = float(row['lambda'])
    return comps


def plot_line_decomposition(tid, epoch, fit, ncols=4):
    """One panel per fitted line complex: continuum-subtracted data, total model, individual Gaussians
    (red = broad, FWHM >= 1200 km/s; green = narrow)."""
    comps = line_complexes()
    params = dict(zip(fit.gauss_result_name, fit.gauss_result))
    line_to_comp = {ln: cn for cn, c in comps.items() for ln in c['lines']}
    groups = {}
    for name in params:
        if not name.endswith('_scale'):
            continue
        stem = name[:-len('_scale')]
        cn = line_to_comp.get(stem.rsplit('_', 1)[0])
        if cn is None or float(params[name]) == 0:
            continue
        groups.setdefault(cn, []).append(stem)

    panels = []
    for cn, stems in groups.items():
        c = comps[cn]
        win = (fit.wave >= c['minwav']) & (fit.wave <= c['maxwav'])
        if win.sum() >= 20:      # skip complexes that are not covered by the spectrum
            panels.append((cn, stems, win))
    if not panels:
        print(f"{tid} {epoch}: no fitted line complexes to plot")
        return

    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False,
                             layout="constrained")
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    for ax, (cn, stems, win) in zip(axes.flat, panels):
        c = comps[cn]
        wmodel = np.linspace(c['minwav'], c['maxwav'], 1500)
        y = fit.line_flux[win]
        ax.plot(fit.wave[win], y, color='k', lw=0.7)
        total = np.zeros_like(wmodel)
        for stem in stems:
            g = [float(params[f"{stem}_{k}"]) for k in ("scale", "centerwave", "sigma")]
            comp = fit.Onegauss(np.log(wmodel), g)
            total += comp
            broad = fit.CalFWHM(g[2]) >= 1200
            ax.plot(wmodel, comp, color="tab:red" if broad else "tab:green", lw=1.1)
        ax.plot(wmodel, total, color="tab:blue", lw=1.8)
        fitted = {st.rsplit('_', 1)[0] for st in stems}
        for ln, lam in c['lines'].items():
            if ln in fitted:
                ax.axvline(lam, color="0.55", ls=":", lw=0.8)
        ax.axhline(0, color="0.8", lw=0.6)
        lo, hi = np.nanpercentile(y, 1), max(np.nanpercentile(y, 99.5), total.max())
        ax.set_ylim(min(lo, 0), hi * 1.1 if hi > 0 else 1)
        ax.set_xlim(c['minwav'], c['maxwav'])
        ax.set_title(cn, fontsize=10)
    for ax in axes.flat[:len(panels)]:
        ax.set_xlabel("Rest wavelength (Å)")
    handles = [plt.Line2D([], [], color=col, lw=lw, label=lab) for col, lw, lab in
               (('k', 0.7, 'data - continuum'), ('tab:blue', 1.8, 'total'),
                ('tab:red', 1.1, 'broad Gaussian'), ('tab:green', 1.1, 'narrow Gaussian'))]
    axes[0, 0].legend(handles=handles, fontsize=7, loc='upper right')
    fig.suptitle(f"{tid}  {epoch}  (z = {fit.z:.4f})")
    fig.savefig(os.path.join(out_dir, f"{tid}_{epoch}_line_decomposition.png"), dpi=200)
    plt.close(fig)


TARGET_COLORS = dict(zip(TARGETS, ['tab:red', 'tab:blue', 'tab:green', 'tab:purple']))
# shade encodes the coadd, marker encodes the line (lightening fraction: 0 = full colour, 1 = white)
SHADE = {'bright': 0.0, 'dim': 0.45}
LINE_STYLE = {'CIV':  dict(marker='*', s=170, label='C IV'),
              'MGII': dict(marker='o', s=55,  label='Mg II'),
              'HB':   dict(marker='D', s=45,  label=r'H$\beta$')}


def _lighten(color, f):
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def load_results(path=RESULTS_CSV):
    return pd.read_csv(path, index_col=['TARGETID', 'epoch'])


def overlay_stars(ax_L=None, ax_M=None, fig=None, results=None):
    """Draw our points on the VAC Lbol-vs-z (ax_L) and MBH-vs-z (ax_M) panels.
    If the axes are not given, they are found in `fig` (default: current figure) by y-label.
    Colour = target; darkest = bright coadd, lighter = dim coadd; marker = line used for the estimate
    (star = C IV, circle = Mg II, diamond = H-beta)."""
    results = results if results is not None else load_results()
    if ax_L is None or ax_M is None:
        fig = fig if fig is not None else plt.gcf()
        for ax in fig.axes:
            lab = ax.get_ylabel()
            if 'bol' in lab and ax_L is None:
                ax_L = ax
            elif 'BH' in lab and ax_M is None:
                ax_M = ax
    if ax_L is None or ax_M is None:
        print("could not find the Lbol / MBH panels")
        return
    for (tid, epoch), row in results.iterrows():
        col = _lighten(TARGET_COLORS.get(tid, 'tab:gray'), SHADE[epoch])
        for ax, prefix in ((ax_L, 'logLbol'), (ax_M, 'logMBH')):
            for line, st in LINE_STYLE.items():
                v = row[f'{prefix}_{line}']
                if np.isfinite(v):
                    ax.scatter(row['z'], v, marker=st['marker'], s=st['s'], color=col,
                               edgecolor='k', linewidth=0.6, zorder=20)

    tids = results.index.get_level_values('TARGETID').unique()
    target_handles = [plt.Line2D([], [], marker='s', ls='', markersize=9, markeredgecolor='k',
                                 color=TARGET_COLORS.get(t, 'tab:gray'), label=str(t)) for t in tids]
    key_handles = [plt.Line2D([], [], marker='s', ls='', markersize=9, markeredgecolor='k',
                              color=_lighten('0.25', SHADE[ep]), label=f'{ep} coadd') for ep in SHADE]
    key_handles += [plt.Line2D([], [], marker=st['marker'], ls='', markersize=11 if st['marker'] == '*' else 8,
                               markeredgecolor='k', color='0.6', label=st['label'])
                    for st in LINE_STYLE.values()]
    ax_L.legend(handles=target_handles, loc='lower right', fontsize=7, title='target', title_fontsize=7)
    ax_M.legend(handles=key_handles, loc='lower right', fontsize=7, title='coadd shade / line marker',
                title_fontsize=7)


def plot_vac_overlay(results=None, catalog_path=None):
    """Their Lbol/MBH-vs-z figure (their plot_density from qsofunc.py) with our stars on top."""
    if path_ex not in sys.path:
        sys.path.insert(0, path_ex)
    from qsofunc import plot_density
    from astropy.io import fits

    catalog_path = catalog_path or VAC_CATALOG
    if catalog_path is None:
        print("set VAC_CATALOG to the VAC catalog FITS file; skipping the overlay figure")
        return
    with fits.open(catalog_path, memmap=True) as h:
        d = h[1].data
        z    = np.array(d['Z_SYS'], dtype=float)
        lbol = np.array(d['LOGLBOL'], dtype=float)
        mbh  = np.array(d['LOGMBH'], dtype=float)
        snr  = np.array(d['SNR_ALL_MEDIAN'], dtype=float)
    # missing LOGLBOL / LOGMBH are 0 in the catalog; SNR_ALL_MEDIAN > 1 as in the paper's Fig. 4
    good = (snr > 1) & (lbol > 0) & (mbh > 0) & np.isfinite(z) & np.isfinite(lbol) & np.isfinite(mbh)

    fig, ax = plt.subplots(2, 1, figsize=(7, 9), sharex=True)

    plot_density(ax[0], z[good], lbol[good], bins=60, range=[[0, 5.5], [41, 49]])
    ax[0].set_ylabel(r'$\log L_{\rm bol}\,[{\rm erg\,s^{-1}}]$')
    ax[0].set_ylim(41, 49)
    ax[0].yaxis.set_major_locator(MultipleLocator(2.)); ax[0].yaxis.set_minor_locator(MultipleLocator(.4))

    plot_density(ax[1], z[good], mbh[good], bins=60, range=[[0, 5.5], [5, 11.5]])
    ax[1].set_ylabel(r'$\log M_{\rm BH}\,[M_\odot]$')
    ax[1].set_ylim(5, 11.5)
    ax[1].yaxis.set_major_locator(MultipleLocator(2.)); ax[1].yaxis.set_minor_locator(MultipleLocator(.4))

    ax[1].set_xlim(0, 5.5)
    ax[1].set_xlabel('redshift')
    ax[1].xaxis.set_major_locator(MultipleLocator(1.)); ax[1].xaxis.set_minor_locator(MultipleLocator(.2))

    overlay_stars(ax[0], ax[1], results=results)
    plt.tight_layout()
    out = os.path.join(out_dir, 'vac_lbol_mbh_vs_z_overlay.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main(overlay_only=False):
    plt.switch_backend('Agg')
    os.makedirs(out_dir, exist_ok=True)
    if overlay_only:
        plot_vac_overlay(load_results())
        return
    from astropy import units as u
    from astropy.constants import c
    assert os.path.exists(os.path.join(path_ex, 'qsopar.fits')), \
        "download qsopar.fits (+ fe_uv.txt, fe_optical.txt) from the VAC repo into path_ex first"

    prepare_params()
    catalog = pd.read_csv(CATALOG, usecols=["TARGETID", "Z"], dtype={"TARGETID": "int64"})
    Z = {tid: get_z(tid, catalog) for tid in TARGETS}
    print("Z_FIT:", Z)

    epoch_fits = {}
    for tid, info in TARGETS.items():
        for epoch in ('bright', 'dim'):
            t0 = timeit.default_timer()
            epoch_fits[(tid, epoch)] = run_fit(info[epoch], Z[tid], f'{tid}_{epoch}')
            print(f'{tid} {epoch}: fit done in {timeit.default_timer() - t0:.1f}s', flush=True)

    rows = {key: {'z': Z[key[0]], **bh_properties(fit, Z[key[0]])} for key, fit in epoch_fits.items()}
    results = pd.DataFrame(rows).T
    results.index.names = ['TARGETID', 'epoch']
    for col in results.columns:
        if col != 'fiducial':
            results[col] = results[col].astype(float)
    results.to_csv(RESULTS_CSV)

    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', None)
    print(results[['z', 'fiducial', 'FWHM_MGII', 'FWHM_CIV', 'logMBH_HB', 'logMBH_MGII', 'logMBH_CIV',
                   'logMBH', 'logMBH_err', 'logLbol', 'logLedd_ratio']].round(3).to_string())
    for tid in TARGETS:
        d = results.loc[(tid, 'bright'), 'logMBH'] - results.loc[(tid, 'dim'), 'logMBH']
        print(f"{tid}: bright - dim (fiducial logMBH) = {d:+.3f} dex")

    eta = 0.10   # radiative efficiency
    acc = results[['z', 'fiducial', 'logLbol', 'logLedd_ratio']].copy()
    l_bol = 10 ** results['logLbol'].astype(float)
    acc['Mdot_Msun_per_yr'] = ((l_bol.to_numpy() * u.erg / u.s) / (eta * c**2)).to_value(u.M_sun / u.yr)
    print(acc.round(3).to_string())
    acc.to_csv(os.path.join(out_dir, 'accretion_all_targets.csv'))

    for tid in TARGETS:
        plot_target(tid, epoch_fits)
        for epoch in ('bright', 'dim'):
            plot_line_decomposition(tid, epoch, epoch_fits[(tid, epoch)])
    print(f"wrote {RESULTS_CSV} and PNGs in {out_dir}")
    plot_vac_overlay(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--overlay-only', action='store_true', help='skip fitting; reuse the saved results CSV')
    main(overlay_only=ap.parse_args().overlay_only)